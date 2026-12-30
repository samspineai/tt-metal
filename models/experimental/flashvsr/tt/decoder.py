# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""FlashVSR tiny conditional decoder (TCDecoder, a TAEHV-style conv decoder) with TTNN, one chip, streaming.

Latent frame + the matching four low-quality frames (pixel-unshuffled) in, four RGB frames out. Frames go through one
at a time, as in the reference's sequential mode: every MemBlock sees the previous frame's input at that depth.
"""

from __future__ import annotations

import torch

import ttnn

BF = ttnn.bfloat16


class _Conv:
    def __init__(self, device, w, b=None, relu=False):
        self.device, self.relu = device, relu
        self.o, self.i, self.k = w.shape[0], w.shape[1], w.shape[2]
        self.w = ttnn.from_torch(w.float().contiguous(), dtype=BF)
        self.b = ttnn.from_torch(b.float().reshape(1, 1, 1, -1).contiguous(), dtype=BF) if b is not None else None
        self.prep = {}
        self.ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )

    def __call__(self, x):
        n, h, w, c = x.shape
        kw = dict(weights_dtype=BF, config_tensors_in_dram=True, act_block_h_override=32)
        if self.relu:
            kw["activation"] = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
        wt, bt = self.prep.get((n, h, w), (self.w, self.b))
        y, (oh, ow), (wt, bt) = ttnn.conv2d(
            input_tensor=x,
            weight_tensor=wt,
            bias_tensor=bt,
            in_channels=self.i,
            out_channels=self.o,
            device=self.device,
            kernel_size=(self.k, self.k),
            stride=(1, 1),
            padding=(self.k // 2, self.k // 2),
            batch_size=n,
            input_height=h,
            input_width=w,
            conv_config=ttnn.Conv2dConfig(**kw),
            compute_config=self.ckc,
            return_output_dim=True,
            return_weights_and_bias=True,
        )
        self.prep[(n, h, w)] = (wt, bt)
        return ttnn.reshape(y, (n, oh, ow, self.o))


# The decoder is a fixed stack. Numbers are the layer indices in the checkpoint ("decoder.<n>...").
# conv: 3x3 conv (True = followed by ReLU); mem: MemBlock; up: nearest 2x; grow: 1x1 conv that makes more frames.
SPEC = [
    ("conv", 1, True),
    ("conv", 3, True),
    ("mem", 5),
    ("mem", 6),
    ("mem", 7),
    ("up",),
    ("grow", 9),
    ("conv", 10, False),
    ("mem", 11),
    ("mem", 12),
    ("mem", 13),
    ("up",),
    ("grow", 15),
    ("conv", 16, False),
    ("mem", 17),
    ("mem", 18),
    ("mem", 19),
    ("up",),
    ("grow", 21),
    ("conv", 22, True),
    ("conv", 24, True),
    ("conv", 26, False),
]


class TtTCDecoder:
    def __init__(self, device, sd):
        """sd: state dict of TCDecoder.ckpt."""
        self.device = device
        self.layers = []
        g = lambda n: sd.get(n)
        for item in SPEC:
            kind = item[0]
            if kind == "conv":
                p = f"decoder.{item[1]}."
                self.layers.append(("conv", _Conv(device, sd[p + "weight"], g(p + "bias"), relu=item[2])))
            elif kind == "mem":
                p = f"decoder.{item[1]}.conv."
                self.layers.append(
                    (
                        "mem",
                        [
                            _Conv(device, sd[p + "0.weight"], sd[p + "0.bias"], relu=True),
                            _Conv(device, sd[p + "2.weight"], sd[p + "2.bias"], relu=True),
                            _Conv(device, sd[p + "4.weight"], sd[p + "4.bias"]),
                        ],
                    )
                )
            elif kind == "up":
                self.layers.append(("up", 2))
            else:
                wt = sd[f"decoder.{item[1]}.conv.weight"]
                c = wt.shape[1]
                assert wt.shape[0] % c == 0
                self.layers.append(("grow", [_Conv(device, wt[k * c : (k + 1) * c]) for k in range(wt.shape[0] // c)]))
        self.clean_mem()

    def clean_mem(self):
        for t in getattr(self, "mem", []) or []:
            if t is not None:
                ttnn.deallocate(t)
        self.mem = [None] * len(self.layers)
        self.first = True

    def _run(self, x, i, out):
        while i < len(self.layers):
            kind, obj = self.layers[i]
            if kind == "conv":
                y = obj(x)
                ttnn.deallocate(x)
                x = y
            elif kind == "mem":
                past = self.mem[i] if self.mem[i] is not None else ttnn.zeros_like(x)
                cat = ttnn.concat([x, past], dim=3)
                ttnn.deallocate(past)
                y = obj[0](cat)
                ttnn.deallocate(cat)
                y2 = obj[1](y)
                ttnn.deallocate(y)
                y = obj[2](y2)
                ttnn.deallocate(y2)
                s = ttnn.relu(ttnn.add(y, x))
                ttnn.deallocate(y)
                self.mem[i] = x
                x = s
            elif kind == "up":
                r = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
                x = ttnn.upsample(r, scale_factor=obj)
                ttnn.deallocate(r)
            elif kind == "grow":
                ys = [c(x) for c in obj]
                ttnn.deallocate(x)
                for y in ys:
                    self._run(y, i + 1, out)
                return
            i += 1
        out.append(ttnn.to_torch(x).float())
        ttnn.deallocate(x)

    @staticmethod
    def host_input(latent, cond4):
        """latent [16, h, w], cond4 [3, 4, 8h, 8w] (the four low-quality frames of this latent) -> [1, h, w, 784]."""
        c, f, hh, ww = cond4.shape
        h, w = hh // 8, ww // 8
        cond = cond4.float().reshape(c, f, h, 8, w, 8).permute(0, 1, 3, 5, 2, 4).reshape(c * f * 64, h, w)
        x = torch.cat([cond, latent.float()], dim=0)
        return (torch.tanh(x / 3) * 3).permute(1, 2, 0).unsqueeze(0).contiguous()

    def decode(self, latents, lq, l0):
        """latents [1, 16, T, h, w] = latent frames l0 .. l0+T-1 of the stream; lq [1, 3, F, H, W] the whole
        low-quality (already resized) video in [-1, 1]. Returns frames [1, 3, n, H, W] in [-1, 1]."""
        out = []
        for j in range(latents.shape[2]):
            t = l0 + j
            idx = [max(0, 4 * t - 3 + k) for k in range(4)]
            x = self.host_input(latents[0, :, j], lq[0][:, idx])
            self._run(ttnn.from_torch(x, dtype=BF, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device), 0, out)
        if self.first:
            out = out[3:]
            self.first = False
        fr = torch.cat(out, dim=0).permute(3, 0, 1, 2).unsqueeze(0)
        return fr * 2 - 1
