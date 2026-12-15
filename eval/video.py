"""Small video helper (H.264 via ffmpeg, falls back to GIF)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np


_CODECS = ["libx264", "libopenh264", "mpeg4"]


def write_video(frames, path: str | Path, fps: int = 10, scale: int = 2) -> None:
    """Write an (T,H,W,3) uint8 stack to ``path`` (.mp4 preferred, .gif fallback)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.stack(frames).astype(np.uint8)
    if scale > 1:
        arr = np.repeat(np.repeat(arr, scale, axis=1), scale, axis=2)

    if path.suffix == ".mp4" and shutil.which("ffmpeg"):
        t, h, w, _ = arr.shape
        for codec in _CODECS:
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                "-i", "-", "-c:v", codec, "-pix_fmt", "yuv420p", "-crf", "20",
                "-b:v", "2M", str(path),
            ]
            proc = subprocess.run(cmd, input=arr.tobytes(), capture_output=True)
            if proc.returncode == 0 and path.exists():
                return
        path = path.with_suffix(".gif")

    from PIL import Image
    imgs = [Image.fromarray(f) for f in arr]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)


def compose(main: np.ndarray, aux: np.ndarray | None = None,
            main_label: str = "front", aux_label: str = "wrist",
            gap: int = 4, bar: int = 16) -> np.ndarray:
    """Stitch two equal-sized RGB frames side by side with a title bar.

    ``main``/``aux`` are (H,W,3) uint8. Returns (H+bar, W*(1 or 2)+gap, 3).
    """
    from PIL import Image, ImageDraw

    h, w, _ = main.shape
    panels = [(main, main_label)] + ([(aux, aux_label)] if aux is not None else [])
    total_w = w * len(panels) + gap * (len(panels) - 1)
    canvas = np.full((h + bar, total_w, 3), 24, np.uint8)
    x = 0
    for frame, _ in panels:
        canvas[bar:, x:x + w] = frame
        x += w + gap
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    x = 0
    for _, label in panels:
        draw.text((x + 4, 3), label, fill=(235, 235, 235))
        x += w + gap
    return np.array(img)
