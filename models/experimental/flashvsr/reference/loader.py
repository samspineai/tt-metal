# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Runs the official FlashVSR v1.1 code on the host CPU as the reference for the tests.

Needs a clone of github.com/OpenImagingLab/FlashVSR (tested at commit 0d403ee) in FLASHVSR_REF. The official code
imports block_sparse_attn, which is CUDA only; here it is replaced by a plain masked attention that computes the same
thing (a query block of 128 tokens attends only to the key blocks its mask row allows)."""

import importlib
import os
import sys
import types

import torch
import torch.nn.functional as F

BLOCK = 128
DIT_CFG = dict(
    dim=1536,
    in_dim=16,
    ffn_dim=8960,
    out_dim=16,
    text_dim=4096,
    freq_dim=256,
    eps=1e-6,
    patch_size=(1, 2, 2),
    num_heads=12,
    num_layers=30,
)


def block_sparse_attn_func(
    q,
    k,
    v,
    cu_q,
    cu_k,
    head_mask_type,
    streaming_info,
    base_blockmask,
    max_q,
    max_k,
    p_dropout,
    deterministic=False,
    softmax_scale=None,
    is_causal=False,
    exact_streaming=False,
    return_attn_probs=False,
):
    m = base_blockmask[0].repeat_interleave(BLOCK, dim=1).repeat_interleave(BLOCK, dim=2)  # [heads, Sq, Sk]
    bias = torch.zeros(m.shape, dtype=q.dtype).masked_fill(~m, float("-inf"))
    dead = ~m.any(dim=-1)  # rows that may attend to nothing give zeros
    bias[dead] = 0
    out = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=bias)
    return out.masked_fill(dead.unsqueeze(-1), 0).transpose(0, 1)


def load_reference(dit_sd, lq_sd, dec_sd, prompt, ref_dir=None):
    ref_dir = ref_dir or os.environ["FLASHVSR_REF"]
    bsa = types.ModuleType("block_sparse_attn")
    bsa.block_sparse_attn_func = block_sparse_attn_func
    sys.modules["block_sparse_attn"] = bsa
    for name, path in (("diffsynth", ref_dir + "/diffsynth"), ("diffsynth.models", ref_dir + "/diffsynth/models")):
        mod = types.ModuleType(name)
        mod.__path__ = [path]
        sys.modules[name] = mod
    sys.path.insert(0, ref_dir + "/examples/WanVSR")
    wd = importlib.import_module("diffsynth.models.wan_video_dit")
    from utils.TCDecoder import build_tcdecoder
    from utils.utils import Causal_LQ4x_Proj

    dit = wd.WanModel(**DIT_CFG)
    dit.load_state_dict(dit_sd, strict=False)
    lq = Causal_LQ4x_Proj(in_dim=3, out_dim=1536, layer_num=1)
    lq.load_state_dict(lq_sd, strict=True)
    dec = build_tcdecoder(
        new_channels=[512, 256, 128, 128], device="cpu", dtype=torch.float32, new_latent_channels=16 + 768
    )
    dec.load_state_dict(dec_sd, strict=False)
    for m in (dit, lq, dec):
        m.float().eval()
    dit.reinit_cross_kv(prompt.float())
    t = dit.time_embedding(wd.sinusoidal_embedding_1d(dit.freq_dim, torch.tensor([1000.0])))
    lq.clear_cache()
    dec.clean_mem()
    return dict(
        dit=dit,
        lq=lq,
        dec=dec,
        t=t,
        t_mod=dit.time_projection(t).unflatten(1, (6, dit.dim)),
        pre_k=[None] * 30,
        pre_v=[None] * 30,
    )


def ref_project(R, video, slices):
    parts = [R["lq"].stream_forward(video[:, :, s0:s1]) for s0, s1 in slices]
    return torch.cat([p[0] for p in parts if p is not None], dim=1)


def ref_denoise(R, noise, lq_tokens, step, sparse_ratio=2.0, kv_ratio=3.0, local_range=11):
    """One streaming step of the official transformer (the loop of the official tiny pipeline)."""
    dit = R["dit"]
    x, (f, h, w) = dit.patchify(noise)
    window = 2 * h * w // 128
    topk = int(window * window * sparse_ratio * 768 * 1280 / (h * w * 256)) - 1
    f0 = 0 if step == 0 else 4 + step * 2
    freqs = torch.cat(
        [
            dit.freqs[0][f0 : f0 + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(f * h * w, 1, -1)
    x = x + lq_tokens
    for i, blk in enumerate(dit.blocks):
        x, R["pre_k"][i], R["pre_v"][i] = blk(
            x,
            None,
            R["t_mod"],
            freqs,
            f,
            h,
            w,
            f // 2,
            topk,
            block_id=i,
            kv_len=int(kv_ratio),
            is_full_block=False,
            is_stream=True,
            pre_cache_k=R["pre_k"][i],
            pre_cache_v=R["pre_v"][i],
            local_range=local_range,
        )
    return noise - dit.unpatchify(dit.head(x, R["t"]), (f, h, w))


def ref_decode(R, latents, video):
    """latents [1, 16, T, h, w] from the start of the stream; video: the input frames that belong to them."""
    return (
        R["dec"]
        .decode_video(latents.transpose(1, 2), parallel=False, show_progress_bar=False, cond=video)
        .transpose(1, 2)
        * 2
        - 1
    )
