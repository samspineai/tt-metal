# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""FlashVSR v1.1 (tiny pipeline: projector + one-step streaming transformer + tiny decoder), all on one chip."""

from __future__ import annotations

import time

import torch

from .decoder import TtTCDecoder
from .dit import TtFlashVSRDiT
from .host import stream_plan
from .lq_proj import TtLQProj

L1_SMALL_SIZE = 32768  # the decoder's convolutions need it; pass it when opening the device


class TtFlashVSR:
    def __init__(self, device, dit_sd, lq_sd, dec_sd, prompt, *, sparse_ratio=2.0, kv_ratio=3.0, local_range=11):
        self.dit = TtFlashVSRDiT.from_state_dict(device, dit_sd, prompt)
        self.lq = TtLQProj(device, lq_sd)
        self.dec = TtTCDecoder(device, dec_sd)
        self.sparse_ratio, self.kv_len, self.local_range = sparse_ratio, int(kv_ratio), local_range

    def reset(self):
        self.dit.reset(), self.lq.clear_cache(), self.dec.clean_mem()

    def project(self, video, slices):
        parts = [self.lq.stream_forward(video[:, :, s0:s1]) for s0, s1 in slices]
        return torch.cat([p for p in parts if p is not None], dim=1)

    def denoise(self, noise, lq_tokens, step, stats=None):
        """One streaming step. noise [1, 16, f, H/8, W/8] -> clean latents of the same shape."""
        x, (f, h, w) = self.dit.patchify(noise)
        window = 2 * h * w // 128
        ratio = self.sparse_ratio * 768 * 1280 / (h * w * 256)
        topk = int(window * window * ratio) - 1
        y = self.dit.forward_tokens(
            x + lq_tokens, f, h, w, 0 if step == 0 else 4 + step * 2, topk, self.kv_len, self.local_range, stats=stats
        )
        pred = y.reshape(1, f, h, w, 1, 2, 2, 16).permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(1, 16, f, h * 2, w * 2)
        return noise - pred

    def __call__(self, video, seed=0, on_step=None):
        """video: [1, 3, 8k+1, H, W] in [-1, 1], already resized to the output size (H and W multiples of 128).
        Returns the upscaled frames [1, 3, n, H, W] in [-1, 1] and one timing row per step."""
        _, _, n, hh, ww = video.shape
        assert hh % 128 == 0 and ww % 128 == 0 and (n - 1) % 8 == 0 and n >= 25
        self.reset()
        noise = torch.randn((1, 16, (n - 1) // 4, hh // 8, ww // 8), generator=torch.Generator().manual_seed(seed))
        frames, rows = [], []
        for step, slices, (l0, l1) in stream_plan(n):
            t0 = time.time()
            tokens = self.project(video, slices)
            t1 = time.time()
            lat = self.denoise(noise[:, :, l0:l1], tokens, step)
            t2 = time.time()
            frames.append(self.dec.decode(lat, video, l0))
            rows.append(
                dict(
                    step=step,
                    frames=frames[-1].shape[2],
                    projector_s=round(t1 - t0, 3),
                    transformer_s=round(t2 - t1, 3),
                    decoder_s=round(time.time() - t2, 3),
                )
            )
            if on_step:
                on_step(rows[-1])
        return torch.cat(frames, dim=2), rows
