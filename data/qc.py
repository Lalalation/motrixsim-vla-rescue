"""Automatic quality gate for collected episodes (advanced goal #6).

Collecting with a scripted expert still produces duds: empty grasps, timeouts,
episodes where the gripper never closes, frames that render black. This script
screens every HDF5 episode and writes a machine-readable report plus a short
Markdown table, so a collection run can drop bad episodes instead of training on
them.

    python -m data.qc --src data/datasets/v2 --out data/datasets/v2/qc_report.json
    python -m data.qc --src data/datasets/v2 --write-keep data/datasets/v2/keep.txt

Checks (all on the stored arrays, no simulator involved):
  success       episode attribute must be true
  score         must be >= the minimum acceptable score
  finite        no NaN / inf in actions or proprio
  images        both cameras must have non-trivial variance (not blank frames)
  gripper       the gripper command must actually change state at least once
  length        episode length inside a sane band
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import h5py
import numpy as np

MIN_SCORE = 10.0         # 5 = grasp only, 10 = grasped *and* stacked (official rubric)
MIN_FRAMES = 30
MAX_FRAMES = 400
MIN_IMG_STD = 2.0        # grey level std; a black frame is ~0
MIN_GRIPPER_TRAVEL = 0.2  # normalised gripper command range


def check_episode(path: str) -> dict:
    rec = {"file": Path(path).name, "ok": True, "reasons": []}
    with h5py.File(path, "r") as h:
        attrs = {k: h.attrs[k] for k in h.attrs}
        act = np.asarray(h["actions"])
        prop = np.asarray(h["proprio"])
        front = np.asarray(h["images/front"])
        wrist = np.asarray(h["images/wrist"])

    rec["seed"] = int(attrs.get("seed", -1))
    rec["success"] = bool(attrs.get("success", False))
    rec["score"] = float(attrs.get("score", 0.0))
    rec["frames"] = int(act.shape[0])

    if not rec["success"]:
        rec["reasons"].append("not_success")
    if rec["score"] < MIN_SCORE:
        rec["reasons"].append(f"score<{MIN_SCORE:g}")
    if not np.isfinite(act).all() or not np.isfinite(prop).all():
        rec["reasons"].append("non_finite")
    if act.shape[0] != prop.shape[0] or act.shape[0] != front.shape[0]:
        rec["reasons"].append("length_mismatch")
    if not (MIN_FRAMES <= rec["frames"] <= MAX_FRAMES):
        rec["reasons"].append("length_out_of_band")

    for name, img in (("front", front), ("wrist", wrist)):
        std = float(img[:: max(1, len(img) // 10)].astype(np.float32).std())
        rec[f"{name}_std"] = round(std, 2)
        if std < MIN_IMG_STD:
            rec["reasons"].append(f"blank_{name}")

    grip = act[:, -1]
    travel = float(grip.max() - grip.min())
    rec["gripper_travel"] = round(travel, 3)
    if travel < MIN_GRIPPER_TRAVEL:
        rec["reasons"].append("gripper_static")

    rec["action_absmax"] = round(float(np.abs(act).max()), 3)
    rec["proprio_std_mean"] = round(float(prop.std(axis=0).mean()), 4)
    rec["ok"] = not rec["reasons"]
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/datasets/v2")
    ap.add_argument("--out", default=None, help="report json path")
    ap.add_argument("--write-keep", default=None, help="write kept episode filenames here")
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.src) / "episodes" / "*.hdf5")))
    if not files:
        raise SystemExit(f"no episodes under {args.src}/episodes")
    recs = [check_episode(f) for f in files]

    kept = [r for r in recs if r["ok"]]
    dropped = [r for r in recs if not r["ok"]]
    reason_counts: dict[str, int] = {}
    for r in dropped:
        for why in r["reasons"]:
            reason_counts[why] = reason_counts.get(why, 0) + 1

    summary = {
        "total": len(recs),
        "kept": len(kept),
        "dropped": len(dropped),
        "keep_rate": round(len(kept) / len(recs), 3),
        "mean_score_kept": round(float(np.mean([r["score"] for r in kept])), 2) if kept else 0.0,
        "mean_frames_kept": int(np.mean([r["frames"] for r in kept])) if kept else 0,
        "reason_counts": reason_counts,
        "episodes": recs,
    }
    out = Path(args.out or (Path(args.src) / "qc_report.json"))
    out.write_text(json.dumps(summary, indent=2))

    if args.write_keep:
        Path(args.write_keep).write_text("\n".join(r["file"] for r in kept) + "\n")

    print(f"[qc] {len(recs)} episodes -> kept {len(kept)} ({summary['keep_rate']:.1%}), "
          f"dropped {len(dropped)}")
    for why, n in sorted(reason_counts.items(), key=lambda kv: -kv[1]):
        print(f"      {why}: {n}")
    print(f"[qc] report -> {out}")


if __name__ == "__main__":
    main()
