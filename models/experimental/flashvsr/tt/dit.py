# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""FlashVSR v1.1 streaming transformer (one-step video upscaler built on the Wan 2.1 1.3B layout) with TTNN, one chip.

Reference: github.com/OpenImagingLab/FlashVSR, diffsynth/models/wan_video_dit.py + pipelines/flashvsr_tiny.py.
What is special about this model and how it is done here:
  * Tokens are worked on in "window order" (windows of 2 x 8 x 8 tokens = 128 tokens). The host reorders once on the
    way in and once on the way out, so on the chip a window is one contiguous 128-token chunk.
  * Self-attention is block sparse: per head, a query window may attend to a key window only if a small score map says
    so. 128 tokens is exactly one SDPA chunk, so the model's window mask is passed as the op's block map and the chip
    skips the masked chunks.
  * Streaming: keys and values of the last windows are kept on the chip between steps.
  * The time step is always 1000, so all time modulation is folded into constants at load.
"""

from __future__ import annotations

import math
import os

import torch

import ttnn

WIN = (2, 8, 8)
BLOCK = WIN[0] * WIN[1] * WIN[2]
MASK_NEG = -1e9


def window_order(f, h, w):
    idx = torch.arange(f * h * w).view(f // WIN[0], WIN[0], h // WIN[1], WIN[1], w // WIN[2], WIN[2])
    return idx.permute(0, 2, 4, 1, 3, 5).reshape(-1)


def local_window_mask(bh, bw, win):
    r, c = torch.meshgrid(torch.arange(bh), torch.arange(bw), indexing="ij")
    r, c = r.reshape(-1), c.reshape(-1)
    sr, sc = r - win // 2, c - win // 2
    in_r = (r[None, :] >= sr[:, None]) & (r[None, :] <= (sr + win - 1)[:, None])
    in_c = (c[None, :] >= sc[:, None]) & (c[None, :] <= (sc + win - 1)[:, None])
    return in_r & in_c


def draft_block_mask(pq, pk, heads, seqlen, topk, local):
    """Same rule as generate_draft_block_mask, from window-mean q and k. pq [nq, D], pk [nk, D] -> bool [heads, nq, nk]."""
    nq, d = pq.shape
    nk = pk.shape[0]
    hd = d // heads
    q = pq.view(nq, heads, hd).permute(1, 0, 2).float()
    k = pk.view(nk, heads, hd).permute(1, 0, 2).float()
    scores = torch.einsum("hld,hmd->hlm", q, k) / math.sqrt(hd)
    loc = local.repeat(nq // local.shape[0], nk // local.shape[1])
    scores = scores.masked_fill(~loc.unsqueeze(0), float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    flat = attn.reshape(heads * seqlen, -1)
    k_top = min(flat.shape[1] - 1, topk)
    thr = torch.topk(flat, k=k_top + 1, dim=1, largest=True).values[:, -1:]
    return (flat > thr).reshape(heads, nq, nk)


def rope_tables(freqs, f0, f, h, w, heads):
    """cos / sin for tokens in natural order, [f*h*w, heads*head_dim], pairs interleaved."""
    fr = torch.cat(
        [
            freqs[0][f0 : f0 + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(f * h * w, -1)
    cos = fr.real.float().repeat_interleave(2, dim=-1).repeat(1, heads)
    sin = fr.imag.float().repeat_interleave(2, dim=-1).repeat(1, heads)
    return cos, sin


class TtFlashVSRDiT:
    def __init__(
        self,
        device,
        sd,
        t_mod,
        t,
        ctx_embedded,
        freqs,
        *,
        dim=1536,
        heads=12,
        layers=30,
        eps=1e-6,
        dtype=ttnn.float32,
        weights_dtype=ttnn.bfloat16,
        mask_mode=None,
    ):
        self.device, self.dim, self.heads, self.eps = device, dim, heads, eps
        self.hd = dim // heads
        self.dtype, self.wd = dtype, weights_dtype
        self.freqs = freqs
        self.mask_mode = mask_mode or os.environ.get("FV_MASK", "map")
        self.ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        grid = device.compute_with_storage_grid_size()
        self.grid, self.core_grid = grid, ttnn.CoreGrid(x=grid.x, y=grid.y)
        self.blocks = []
        ctx_len = ctx_embedded.shape[1]
        self.ctx_len = ctx_len
        for i in range(layers):
            p = f"blocks.{i}."
            mod = (sd[p + "modulation"].float() + t_mod.float())[0]  # [6, dim]
            b = {}
            w = torch.cat([sd[p + f"self_attn.{n}.weight"] for n in "qkv"], dim=0)
            bias = torch.cat([sd[p + f"self_attn.{n}.bias"] for n in "qkv"], dim=0)
            b["qkv"] = (self._t(w.T, self.wd), self._t(bias.reshape(1, 1, -1)))
            b["nq"] = self._t(sd[p + "self_attn.norm_q.weight"].reshape(1, 1, -1))
            b["nk"] = self._t(sd[p + "self_attn.norm_k.weight"].reshape(1, 1, -1))
            b["o"] = self._lin(sd, p + "self_attn.o")
            b["n1"] = (self._t((1 + mod[1]).reshape(1, 1, -1)), self._t(mod[0].reshape(1, 1, -1)))
            b["g1"] = self._t(mod[2].reshape(1, 1, -1))
            b["n2"] = (self._t((1 + mod[4]).reshape(1, 1, -1)), self._t(mod[3].reshape(1, 1, -1)))
            b["g2"] = self._t(mod[5].reshape(1, 1, -1))
            b["n3"] = (
                self._t(sd[p + "norm3.weight"].reshape(1, 1, -1)),
                self._t(sd[p + "norm3.bias"].reshape(1, 1, -1)),
            )
            b["cq"] = self._lin(sd, p + "cross_attn.q")
            b["cnq"] = self._t(sd[p + "cross_attn.norm_q.weight"].reshape(1, 1, -1))
            b["co"] = self._lin(sd, p + "cross_attn.o")
            # text keys / values never change: computed once on the host in fp32
            ck = ctx_embedded.float() @ sd[p + "cross_attn.k.weight"].float().T + sd[p + "cross_attn.k.bias"].float()
            ck = ck * torch.rsqrt(ck.pow(2).mean(-1, keepdim=True) + eps) * sd[p + "cross_attn.norm_k.weight"].float()
            cv = ctx_embedded.float() @ sd[p + "cross_attn.v.weight"].float().T + sd[p + "cross_attn.v.bias"].float()
            sp = lambda x: x.view(1, ctx_len, heads, self.hd).permute(0, 2, 1, 3)
            b["ck"], b["cv"] = self._t(sp(ck), ttnn.bfloat16), self._t(sp(cv), ttnn.bfloat16)
            b["f1"] = self._lin(sd, p + "ffn.0")
            b["f2"] = self._lin(sd, p + "ffn.2")
            self.blocks.append(b)
        hm = (sd["head.modulation"].float() + t.float().unsqueeze(1))[0]  # [2, dim]
        self.head_n = (self._t((1 + hm[1]).reshape(1, 1, -1)), self._t(hm[0].reshape(1, 1, -1)))
        self.head = self._lin(sd, "head.head")
        pw = sd["patch_embedding.weight"]
        self.patch = (
            self._t(pw.reshape(pw.shape[0], -1).T, self.wd),
            self._t(sd["patch_embedding.bias"].reshape(1, 1, -1)),
        )
        self.reset()

    @classmethod
    def from_state_dict(cls, device, sd, prompt, **kw):
        """sd: the transformer checkpoint; prompt: the cached text-encoder output [1, L, 4096]."""
        from .host import rope_freqs, text_embedding, time_constants

        sd = {k: v.float() for k, v in sd.items()}
        t, t_mod = time_constants(sd)
        return cls(
            device,
            sd,
            t_mod,
            t,
            text_embedding(sd, prompt),
            rope_freqs(sd["blocks.0.self_attn.q.weight"].shape[0] // kw.get("heads", 12)),
            **kw,
        )

    # ---- helpers
    def _t(self, x, dtype=None, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dtype or self.dtype, layout=layout, device=self.device)

    def _lin(self, sd, name):
        return (self._t(sd[name + ".weight"].T, self.wd), self._t(sd[name + ".bias"].reshape(1, 1, -1)))

    def linear(self, x, wb):
        return ttnn.linear(x, wb[0], bias=wb[1], compute_kernel_config=self.ckc, core_grid=self.core_grid)

    def norm(self, x, wb):
        return ttnn.layer_norm(x, weight=wb[0], bias=wb[1], epsilon=self.eps, compute_kernel_config=self.ckc)

    def rms(self, x, g):
        ms = ttnn.mean(x * x, dim=-1, keepdim=True)
        return x * ttnn.rsqrt(ms + self.eps) * g

    def heads_split(self, x):
        s = x.shape[1]
        x = ttnn.reshape(x, (1, s, self.heads, self.hd))
        return ttnn.typecast(ttnn.permute(x, (0, 2, 1, 3)), ttnn.bfloat16)

    def heads_merge(self, x):
        x = ttnn.transformer.concatenate_heads(x)
        return ttnn.typecast(x, self.dtype) if self.dtype != ttnn.bfloat16 else x

    def sdpa_cfg(self, qc=BLOCK, kc=BLOCK):
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid, q_chunk_size=qc, k_chunk_size=kc, exp_approx_mode=False
        )

    def reset(self):
        """Forget the stream (start of a new video)."""
        for name in ("cache_k", "cache_v"):
            for t in getattr(self, name, []) or []:
                if t is not None:
                    ttnn.deallocate(t)
        n = len(self.blocks)
        self.cache_k, self.cache_v, self.cache_pk = [None] * n, [None] * n, [None] * n
        self.step = 0

    def load_cache(self, i, k_w, v_w):
        """Test hook: put reference cache tensors ([windows, 128, dim], window order) on the chip."""
        nb = k_w.shape[0]
        sp = lambda x: x.reshape(1, nb * BLOCK, self.heads, self.hd).permute(0, 2, 1, 3)
        self.cache_k[i], self.cache_v[i] = self._t(sp(k_w.float()), ttnn.bfloat16), self._t(
            sp(v_w.float()), ttnn.bfloat16
        )
        self.cache_pk[i] = k_w.float().mean(dim=1)

    # ---- one transformer block
    def block(self, i, x, cos, sin, f, h, w, topk, kv_len, local, stats=None):
        b = self.blocks[i]
        s = x.shape[1]
        nbq, one_len, seqlen = s // BLOCK, (h // WIN[1]) * (w // WIN[2]), f // WIN[0]
        y = self.norm(x, b["n1"])
        qkv = self.linear(y, b["qkv"])
        d = self.dim
        q = self.rms(qkv[:, :, :d], b["nq"])
        k = self.rms(qkv[:, :, d : 2 * d], b["nk"])
        v = qkv[:, :, 2 * d :]
        q = q * cos + ttnn.alt_complex_rotate90(q) * sin
        k = k * cos + ttnn.alt_complex_rotate90(k) * sin
        pq = ttnn.to_torch(ttnn.mean(ttnn.reshape(q, (1, nbq, BLOCK, d)), dim=2)).float().reshape(nbq, d)
        pk = ttnn.to_torch(ttnn.mean(ttnn.reshape(k, (1, nbq, BLOCK, d)), dim=2)).float().reshape(nbq, d)
        q, k, v = self.heads_split(q), self.heads_split(k), self.heads_split(v)
        if self.cache_k[i] is not None:
            k_all = ttnn.concat([self.cache_k[i], k], dim=2)
            v_all = ttnn.concat([self.cache_v[i], v], dim=2)
            pk_all = torch.cat([self.cache_pk[i], pk], dim=0)
            ttnn.deallocate(self.cache_k[i]), ttnn.deallocate(self.cache_v[i]), ttnn.deallocate(k), ttnn.deallocate(v)
        else:
            k_all, v_all, pk_all = k, v, pk
        nbk = pk_all.shape[0]
        mask = draft_block_mask(pq, pk_all, self.heads, seqlen, topk, local)  # [heads, nbq, nbk]
        if stats is not None:
            stats.append((float(mask.float().mean()), int((~mask.any(-1)).sum())))
        tt_map = ttnn.from_torch(mask.to(torch.int32).unsqueeze(0), layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
        if self.mask_mode == "dense":
            m = (
                (~mask)
                .float()
                .mul(MASK_NEG)
                .unsqueeze(0)
                .repeat_interleave(BLOCK, dim=2)
                .repeat_interleave(BLOCK, dim=3)
            )
            tt_mask = self._t(m, ttnn.bfloat4_b)
        else:  # "map": an all-zero mask made once per shape (the op wants one, with a head dim); the block map masks
            key = (s, nbk)
            if getattr(self, "_zero_key", None) != key:
                if getattr(self, "_zero_mask", None) is not None:
                    ttnn.deallocate(self._zero_mask)
                self._zero_mask = ttnn.zeros(
                    (1, self.heads, s, nbk * BLOCK), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=self.device
                )
                self._zero_key = key
            tt_mask = self._zero_mask
        a = ttnn.transformer.scaled_dot_product_attention(
            q,
            k_all,
            v_all,
            is_causal=False,
            attn_mask=tt_mask,
            attn_mask_block_map=tt_map,
            program_config=self.sdpa_cfg(),
            compute_kernel_config=self.ckc,
        )
        ttnn.deallocate(q), ttnn.deallocate(tt_map)
        if self.mask_mode == "dense":
            ttnn.deallocate(tt_mask)
        # keep at most kv_len time slots for the next step
        if nbk // one_len > kv_len:
            keep = (nbk - one_len) * BLOCK
            self.cache_k[i] = k_all[:, :, one_len * BLOCK :, :]
            self.cache_v[i] = v_all[:, :, one_len * BLOCK :, :]
            ttnn.deallocate(k_all), ttnn.deallocate(v_all)
            self.cache_pk[i] = pk_all[one_len:]
        else:
            self.cache_k[i], self.cache_v[i], self.cache_pk[i] = k_all, v_all, pk_all
        x = x + self.linear(self.heads_merge(a), b["o"]) * b["g1"]
        # text cross-attention (constant keys / values)
        y = self.norm(x, b["n3"])
        cq = self.heads_split(self.rms(self.linear(y, b["cq"]), b["cnq"]))
        a = ttnn.transformer.scaled_dot_product_attention(
            cq,
            b["ck"],
            b["cv"],
            is_causal=False,
            program_config=self.sdpa_cfg(BLOCK, 256),
            compute_kernel_config=self.ckc,
        )
        x = x + self.linear(self.heads_merge(a), b["co"])
        y = self.norm(x, b["n2"])
        y = ttnn.gelu(self.linear(y, b["f1"]), fast_and_approximate_mode=False)
        x = x + self.linear(y, b["f2"]) * b["g2"]
        return x

    def forward_tokens(self, x_tokens, f, h, w, f0, topk, kv_len, local_range, taps=None, stats=None):
        """x_tokens: [1, f*h*w, dim] torch, natural order, low-quality features already added. Returns head output."""
        order = window_order(f, h, w)
        cos, sin = rope_tables(self.freqs, f0, f, h, w, self.heads)
        cos, sin = self._t(cos[order].unsqueeze(0)), self._t(sin[order].unsqueeze(0))
        local = local_window_mask(h // WIN[1], w // WIN[2], local_range)
        x = self._t(x_tokens[:, order].float())
        inv = torch.argsort(order)
        for i in range(len(self.blocks)):
            x = self.block(i, x, cos, sin, f, h, w, topk, kv_len, local, stats)
            if taps is not None:
                taps.append(ttnn.to_torch(x).float()[:, inv])
        y = self.linear(self.norm(x, self.head_n), self.head)
        self.step += 1
        return ttnn.to_torch(y).float()[:, inv]

    def patchify(self, latents):
        """[1, 16, f, H, W] -> tokens [1, f*h*w, dim] on the host side input (linear runs on the chip)."""
        b, c, f, hh, ww = latents.shape
        x = (
            latents.reshape(b, c, f, hh // 2, 2, ww // 2, 2)
            .permute(0, 2, 3, 5, 1, 4, 6)
            .reshape(b, f * (hh // 2) * (ww // 2), c * 4)
        )
        return ttnn.to_torch(self.linear(self._t(x.float()), self.patch)).float(), (f, hh // 2, ww // 2)
