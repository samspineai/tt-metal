# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""FlashVSR v1.1 on one chip against the official code on the host CPU, part by part, over two streaming steps.

Needs FLASHVSR_REF (clone of the official repository), FLASHVSR_PROMPT (its posi_prompt.pth) and optionally
FLASHVSR_CKPT (local copy of the weights; default: Hugging Face download)."""

import os

import pytest
import torch
from loguru import logger

from models.experimental.flashvsr.common import pcc, synthetic_video
from models.experimental.flashvsr.reference.loader import load_reference, ref_decode, ref_denoise, ref_project
from models.experimental.flashvsr.tt import TtFlashVSR
from models.experimental.flashvsr.tt.host import load_checkpoints, stream_plan
from models.experimental.flashvsr.tt.pipeline import L1_SMALL_SIZE


@pytest.mark.skipif(
    "FLASHVSR_REF" not in os.environ, reason="set FLASHVSR_REF to a clone of the official FlashVSR repository"
)
@pytest.mark.parametrize("device_params", [{"l1_small_size": L1_SMALL_SIZE}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_flashvsr_parts(mesh_device):
    frames, height, width = 33, 384, 640  # two steps: the 6-latent-frame first step and one 2-latent-frame step
    sparse_ratio = 0.25  # low enough that the block-sparse mask really removes blocks at this small size
    torch.manual_seed(0)
    weights = load_checkpoints()
    video = synthetic_video(frames, height, width)
    noise = torch.randn(1, 16, (frames - 1) // 4, height // 8, width // 8)
    R = load_reference(*weights)
    tt = TtFlashVSR(mesh_device, *weights, sparse_ratio=sparse_ratio)
    ref_lat, tt_frames, kept = [], [], []
    with torch.no_grad():
        for step, slices, (l0, l1) in stream_plan(frames):
            r_tok, t_tok = ref_project(R, video, slices), tt.project(video, slices)
            r_lat = ref_denoise(R, noise[:, :, l0:l1], r_tok, step, sparse_ratio=sparse_ratio)
            stats = []
            t_lat = tt.denoise(noise[:, :, l0:l1], r_tok, step, stats=stats)
            kept.append(sum(s[0] for s in stats) / len(stats))
            p_tok, p_lat = pcc(t_tok, r_tok), pcc(t_lat, r_lat)
            logger.info(
                f"step {step}: projector pcc {p_tok:.6f} transformer pcc {p_lat:.6f} blocks kept {kept[-1]:.3f}"
            )
            assert p_tok > 0.999 and p_lat > 0.999
            ref_lat.append(r_lat)
            tt_frames.append(tt.dec.decode(r_lat, video, l0))
        n_latent = sum(x.shape[2] for x in ref_lat)
        r_frames = ref_decode(R, torch.cat(ref_lat, dim=2), video[:, :, : 4 * n_latent - 3])
    t_frames = torch.cat(tt_frames, dim=2)
    p_dec = pcc(t_frames, r_frames)
    logger.info(f"decoder pcc {p_dec:.6f} over {t_frames.shape[2]} frames")
    assert t_frames.shape == r_frames.shape and p_dec > 0.999
    assert min(kept) < 0.9, "the sparse mask did not remove anything, so the test did not exercise it"
