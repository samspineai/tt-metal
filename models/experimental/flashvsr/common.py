# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the demo and the tests."""

import torch


def pcc(a, b):
    return torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1].item()


def synthetic_video(frames, height, width, seed=0):
    """A soft, slowly moving pattern in [-1, 1] that looks like an upscaled low-quality clip: [1, 3, frames, H, W]."""
    g = torch.Generator().manual_seed(seed)
    base = torch.nn.functional.interpolate(
        torch.rand(1, 3, 24, 40, generator=g), size=(height + 64, width + 64), mode="bicubic", align_corners=False
    ).clamp(0, 1)[0]
    out = [base[:, t // 2 : t // 2 + height, t : t + width] for t in range(frames)]
    return (torch.stack(out, dim=1) * 2 - 1).unsqueeze(0)
