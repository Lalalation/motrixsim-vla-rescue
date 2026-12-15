"""How many pixels does the target block actually occupy?

Resolution only matters if the object is small in the image.  This measures it
directly: same seed, same scene, 128x128 (v2) vs 256x256 (v3_256), first frame,
both cameras.  Yellow / orange blocks are found by colour thresholding and
reported as pixel area + bounding box.

    python -m analysis.resolution_probe --a data/datasets/v2 --b data/datasets/v3_256
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def mask_for(img: np.ndarray, name: str) -> np.ndarray:
    r = img[..., 0].astype(np.int16)
    g = img[..., 1].astype(np.int16)
    b = img[..., 2].astype(np.int16)
    if name == "yellow":
        return (r > 140) & (g > 110) & (b < 110) & (r - b > 60) & (g - b > 40)
    return (r > 130) & (g > 60) & (g < 170) & (b < 90) & (r - g > 50)


def measure(img: np.ndarray, color: str) -> dict:
    m = mask_for(img, color)
    area = int(m.sum())
    if area == 0:
        return {"area_px": 0, "bbox_w": 0, "bbox_h": 0, "size_px": 0}
    ys, xs = np.nonzero(m)
    w = int(xs.max() - xs.min() + 1)
    h = int(ys.max() - ys.min() + 1)
    return {"area_px": area, "bbox_w": w, "bbox_h": h, "size_px": max(w, h)}


def probe(ds: Path, idx: int = 0) -> dict:
    f = ds / "episodes" / f"ep_{idx:05d}.hdf5"
    with h5py.File(f, "r") as h:
        out = {"file": str(f), "shape": list(h["images/front"].shape[1:3])}
        for cam in ["front", "wrist"]:
            frames = h[f"images/{cam}"][...]
            per_color = {}
            for c in ["yellow", "orange"]:
                best = {"area_px": 0, "bbox_w": 0, "bbox_h": 0, "size_px": 0}
                best_t = -1
                for t in range(frames.shape[0]):
                    m = measure(frames[t], c)
                    if m["area_px"] > best["area_px"]:
                        best, best_t = m, t
                best["frame"] = best_t
                per_color[c] = best
            out[cam] = per_color
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="data/datasets/v2")
    ap.add_argument("--b", default="data/datasets/v3_256")
    ap.add_argument("--out", default="analysis/resolution_probe.json")
    args = ap.parse_args()

    a = probe(Path(args.a))
    b = probe(Path(args.b))
    blob = {"128": a, "256": b}
    Path(args.out).write_text(json.dumps(blob, indent=2))

    lines = ["# Target size in pixels: 128x128 vs 256x256", "",
             "Largest bounding box the block reaches in the episode (best case for the policy).", "",
             "| camera | colour | 128 px frame | 256 px frame | growth |",
             "| --- | --- | --- | --- | --- |"]
    for cam in ["front", "wrist"]:
        for c in ["yellow", "orange"]:
            s1 = a[cam][c]["size_px"]
            s2 = b[cam][c]["size_px"]
            lines.append(f"| {cam} | {c} | {a[cam][c]['bbox_w']}x{a[cam][c]['bbox_h']} "
                         f"({a[cam][c]['area_px']} px, t={a[cam][c]['frame']}) | "
                         f"{b[cam][c]['bbox_w']}x{b[cam][c]['bbox_h']} "
                         f"({b[cam][c]['area_px']} px, t={b[cam][c]['frame']}) | "
                         f"{s2 / s1 if s1 else float('nan'):.1f}x |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
