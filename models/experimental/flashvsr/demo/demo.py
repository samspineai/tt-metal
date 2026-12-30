# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Upscale a video with FlashVSR v1.1 on one Tenstorrent chip.

python models/experimental/flashvsr/demo/demo.py --video in.mp4 --out out.mp4 --scale 2
"""

import argparse
import json
import time

import numpy as np
import torch

import ttnn
from models.experimental.flashvsr.tt import TtFlashVSR
from models.experimental.flashvsr.tt.host import load_checkpoints, match_color, usable_frames
from models.experimental.flashvsr.tt.pipeline import L1_SMALL_SIZE


def read_video(path, scale, max_frames):
    """Frames resized by scale (bicubic) and center-cropped to multiples of 128: [1, 3, F, H, W] in [-1, 1], fps."""
    import av
    from PIL import Image

    c = av.open(path)
    fps = float(c.streams.video[0].average_rate or 24)
    src = [f.to_image().convert("RGB") for f in c.decode(video=0)]
    c.close()
    if max_frames:
        src = src[:max_frames]
    src = src + [src[-1]] * 4  # the last four frames of a stream are not produced; pad so every real frame comes out
    src = src[: usable_frames(len(src))]
    sw, sh = round(src[0].width * scale), round(src[0].height * scale)
    tw, th = sw // 128 * 128, sh // 128 * 128
    left, top = (sw - tw) // 2, (sh - th) // 2
    up = [im.resize((sw, sh), Image.BICUBIC).crop((left, top, left + tw, top + th)) for im in src]
    x = torch.stack([torch.from_numpy(np.array(im, np.uint8)) for im in up]).float().permute(3, 0, 1, 2) / 255 * 2 - 1
    return x.unsqueeze(0), fps


def write_video(path, frames, fps):
    import av

    u8 = ((frames[0].permute(1, 2, 3, 0) + 1) * 127.5).clamp(0, 255).numpy().astype(np.uint8)
    c = av.open(path, "w")
    s = c.add_stream("libx264", rate=int(round(fps)))
    s.height, s.width = u8.shape[1:3]
    s.pix_fmt = "yuv420p"
    s.options = {"crf": "14"}
    for f in u8:
        for p in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument(
        "--ckpt", default=None, help="folder with the FlashVSR-v1.1 weights (default: FLASHVSR_CKPT or download)"
    )
    ap.add_argument(
        "--prompt", default=None, help="posi_prompt.pth from the official repository (default: FLASHVSR_PROMPT)"
    )
    ap.add_argument("--no-color-fix", action="store_true")
    a = ap.parse_args()
    video, fps = read_video(a.video, a.scale, a.max_frames)
    print(f"output {video.shape[4]}x{video.shape[3]}, {video.shape[2]} frames in")
    weights = load_checkpoints(a.ckpt, a.prompt)
    device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=L1_SMALL_SIZE)
    try:
        model = TtFlashVSR(device, *weights)
        t0 = time.time()
        frames, rows = model(video, on_step=lambda r: print(json.dumps(r), flush=True))
        total = time.time() - t0
    finally:
        ttnn.close_mesh_device(device)
    if not a.no_color_fix:
        frames = match_color(frames, video)
    write_video(a.out, frames, fps)
    warm = rows[2:] or rows
    per = sum(r["projector_s"] + r["transformer_s"] + r["decoder_s"] for r in warm) / len(warm)
    print(
        f"{frames.shape[2]} frames in {total:.1f} s; after warm-up {per:.2f} s per 8 frames ({8 / per:.2f} frames per second)"
    )


if __name__ == "__main__":
    main()
