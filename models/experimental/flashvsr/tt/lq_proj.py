# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""FlashVSR low-quality-video projector (Causal_LQ4x_Proj) with TTNN, one chip, streaming.

The two layers are causal 3D convolutions, kernel (4, 3, 3), stride (2, 1, 1), with 768 -> 2048 -> 3072 channels on a
small map (H/16 x W/16). With that many channels they are matrix multiplies in disguise, so each is run as nine
plain linears, one per spatial tap, over the four input frames joined on the channel axis; the nine results are
shifted and summed. Edge padding is "replicate", as in the reference.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

import ttnn

TAPS = [(kh, kw) for kh in range(3) for kw in range(3)]


class TtLQProj:
    def __init__(self, device, sd, *, dtype=ttnn.float32, weights_dtype=ttnn.bfloat16):
        self.device, self.dtype, self.wd = device, dtype, weights_dtype
        self.ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        g = device.compute_with_storage_grid_size()
        self.core_grid = ttnn.CoreGrid(x=g.x, y=g.y)
        self.c1 = self._conv_w(sd["conv1.weight"].float(), sd["conv1.bias"].float())
        self.c2 = self._conv_w(sd["conv2.weight"].float(), sd["conv2.bias"].float())
        self.g1 = self._t(sd["norm1.gamma"].float().reshape(1, 1, 1, -1))
        self.g2 = self._t(sd["norm2.gamma"].float().reshape(1, 1, 1, -1))
        self.lin = (
            self._t(sd["linear_layers.0.weight"].float().T, self.wd),
            self._t(sd["linear_layers.0.bias"].float().reshape(1, 1, 1, -1)),
        )
        self.cache1, self.cache2, self.clip_idx = None, None, 0

    def _t(self, x, dtype=None):
        return ttnn.from_torch(x.contiguous(), dtype=dtype or self.dtype, layout=ttnn.TILE_LAYOUT, device=self.device)

    def _conv_w(self, w, b):
        o, c, kt = w.shape[:3]
        taps = [self._t(w[:, :, :, kh, kw].permute(0, 2, 1).reshape(o, kt * c).T, self.wd) for kh, kw in TAPS]
        return taps, self._t(b.reshape(1, 1, 1, -1)), o

    def clear_cache(self):
        for c in (self.cache1, self.cache2):
            for t in c or []:
                ttnn.deallocate(t)
        self.cache1, self.cache2, self.clip_idx = None, None, 0

    def _pad(self, x):
        h, w = x.shape[1], x.shape[2]
        y = ttnn.concat([x[:, :1], x, x[:, h - 1 :]], dim=1)
        z = ttnn.concat([y[:, :, :1], y, y[:, :, w - 1 :]], dim=2)
        ttnn.deallocate(y)
        return z

    def _conv(self, frames, wb):
        """frames: four edge-padded maps [1, h+2, w+2, C] in time order -> one map [1, h, w, O]."""
        taps, bias, o = wb
        x = ttnn.concat(frames, dim=3)
        hp, wp, c4 = x.shape[1], x.shape[2], x.shape[3]
        flat = ttnn.reshape(x, (1, 1, hp * wp, c4))
        acc = None
        for (kh, kw), wk in zip(TAPS, taps):
            y = ttnn.linear(flat, wk, compute_kernel_config=self.ckc, core_grid=self.core_grid)
            y4 = ttnn.reshape(y, (1, hp, wp, o))
            s = y4[:, kh : kh + hp - 2, kw : kw + wp - 2, :]
            ttnn.deallocate(y4)
            if acc is None:
                acc = s
            else:
                acc2 = acc + s
                ttnn.deallocate(acc), ttnn.deallocate(s)
                acc = acc2
        ttnn.deallocate(flat)
        return acc + bias

    def _norm_act(self, x, g):
        y = x * ttnn.rsqrt(ttnn.mean(x * x, dim=-1, keepdim=True)) * g
        ttnn.deallocate(x)
        return ttnn.silu(y)

    def stream_forward(self, clip):
        """clip: [1, 3, T, H, W] torch in [-1, 1] (T = 1 on the first call, then 4). Returns tokens [1, h*w, dim] or None."""
        first = self.clip_idx == 0
        if first:
            clip = torch.cat([clip[:, :, :1].repeat(1, 1, 3, 1, 1), clip], dim=2)
        _, c, t, hh, ww = clip.shape
        h, w = hh // 16, ww // 16
        x = clip[0].float().reshape(c, t, h, 16, w, 16).permute(1, 0, 3, 5, 2, 4).reshape(t, c * 256, h, w)
        x = F.pad(x, (1, 1, 1, 1), mode="replicate").permute(0, 2, 3, 1)
        new = [self._t(x[i : i + 1]) for i in range(t)]
        seq = (self.cache1 if self.cache1 is not None else [new[0], new[0]]) + new
        ys = [
            self._norm_act(self._conv(seq[2 * j : 2 * j + 4], self.c1), self.g1) for j in range((len(seq) - 4) // 2 + 1)
        ]
        for old in (self.cache1 or []) + new[:-2]:
            ttnn.deallocate(old)
        self.cache1 = new[-2:]
        yp = [self._pad(y) for y in ys]
        for y in ys:
            ttnn.deallocate(y)
        self.clip_idx += 1
        if first:
            self.cache2 = yp[-2:]
            return None
        seq = self.cache2 + yp
        z = self._norm_act(self._conv(seq[:4], self.c2), self.g2)
        for old in self.cache2:
            ttnn.deallocate(old)
        self.cache2 = yp[-2:]
        out = ttnn.linear(z, self.lin[0], bias=self.lin[1], compute_kernel_config=self.ckc, core_grid=self.core_grid)
        res = ttnn.to_torch(out).float().reshape(1, h * w, -1)
        ttnn.deallocate(z), ttnn.deallocate(out)
        return res
