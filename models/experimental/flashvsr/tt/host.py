# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Small host-side pieces of FlashVSR: constants that never change during a run, and the streaming schedule."""

import os

import torch
import torch.nn.functional as F

HF_REPO = "JunhaoZhuang/FlashVSR-v1.1"
FILES = dict(dit="diffusion_pytorch_model_streaming_dmd.safetensors", lq="LQ_proj_in.ckpt", dec="TCDecoder.ckpt")


def load_checkpoints(ckpt_dir=None, prompt_path=None):
    """Returns (transformer, projector, decoder state dicts, prompt tensor). ckpt_dir: a local copy of the
    Hugging Face repo; prompt_path: posi_prompt.pth from the official code repo (examples/WanVSR/prompt_tensor)."""
    from safetensors.torch import load_file

    ckpt_dir = ckpt_dir or os.environ.get("FLASHVSR_CKPT")
    if ckpt_dir is None:
        from huggingface_hub import snapshot_download

        ckpt_dir = snapshot_download(HF_REPO, allow_patterns=list(FILES.values()))
    prompt_path = prompt_path or os.environ.get("FLASHVSR_PROMPT")
    if prompt_path is None:
        raise ValueError("set FLASHVSR_PROMPT to posi_prompt.pth from the official FlashVSR repository")
    dit = load_file(os.path.join(ckpt_dir, FILES["dit"]))
    lq = torch.load(os.path.join(ckpt_dir, FILES["lq"]), map_location="cpu", weights_only=True)
    dec = torch.load(os.path.join(ckpt_dir, FILES["dec"]), map_location="cpu", weights_only=True)
    prompt = torch.load(prompt_path, map_location="cpu", weights_only=True)
    return dit, lq, dec, prompt.float()


def time_constants(sd, timestep=1000.0, freq_dim=256):
    """The model always runs at one time step, so its time embedding is a constant: (t [1, dim], t_mod [1, 6, dim])."""
    pos = torch.tensor([timestep], dtype=torch.float64)
    ang = torch.outer(pos, torch.pow(10000, -torch.arange(freq_dim // 2, dtype=torch.float64).div(freq_dim // 2)))
    x = torch.cat([torch.cos(ang), torch.sin(ang)], dim=1).float()
    t = F.linear(
        F.silu(F.linear(x, sd["time_embedding.0.weight"], sd["time_embedding.0.bias"])),
        sd["time_embedding.2.weight"],
        sd["time_embedding.2.bias"],
    )
    t_mod = F.linear(F.silu(t), sd["time_projection.1.weight"], sd["time_projection.1.bias"])
    return t, t_mod.unflatten(1, (6, t.shape[1]))


def text_embedding(sd, prompt):
    x = F.linear(prompt.float(), sd["text_embedding.0.weight"], sd["text_embedding.0.bias"])
    return F.linear(F.gelu(x, approximate="tanh"), sd["text_embedding.2.weight"], sd["text_embedding.2.bias"])


def rope_freqs(head_dim, end=1024, theta=10000.0):
    def one(dim):
        fr = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].double() / dim))
        fr = torch.outer(torch.arange(end), fr)
        return torch.polar(torch.ones_like(fr), fr)

    return one(head_dim - 2 * (head_dim // 3)), one(head_dim // 3), one(head_dim // 3)


def stream_plan(num_frames):
    """Per step: (step, [frame slices of the input video the projector consumes], (first, last+1) latent frame)."""
    plan = []
    for step in range((num_frames - 1) // 8 - 2):
        if step == 0:
            plan.append((0, [(max(0, i * 4 - 3), (i + 1) * 4 - 3) for i in range(7)], (0, 6)))
        else:
            plan.append(
                (step, [(step * 8 + 17 + i * 4, step * 8 + 21 + i * 4) for i in range(2)], (4 + step * 2, 6 + step * 2))
            )
    return plan


def usable_frames(n):
    """The pipeline consumes 8k + 1 frames and needs at least 25."""
    return ((n - 1) // 8) * 8 + 1


def match_color(frames, style):
    """Per frame and channel, match mean and spread to the input (the simple one of the reference's two color fixes)."""
    n = min(frames.shape[2], style.shape[2])
    x, y = frames[:, :, :n], style[:, :, :n]
    mx, sx = x.mean((3, 4), keepdim=True), x.var((3, 4), keepdim=True).add(1e-5).sqrt()
    my, sy = y.mean((3, 4), keepdim=True), y.var((3, 4), keepdim=True).add(1e-5).sqrt()
    return ((x - mx) / sx * sy + my).clamp(-1, 1)
