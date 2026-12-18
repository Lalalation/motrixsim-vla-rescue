"""Merge split run_eval outputs (and log-only episodes) into one result directory.

The official 20-episode evaluation (seed0=5000, episodes=20, replan=8, img 128,
max_steps 150, video) was run in three pieces after a host OOM killed the first
process at episode 7:

* seeds 5000..5006 -- process was SIGKILLed (rc=137) before it could flush
  ``episodes.json``; only the per-episode stdout lines in ``/root/eval_20a.log``
  and the 7 videos survived.  They are recovered as *log-only* records
  (score / success / steps; grasp = score>=5, place = score>=10;
  colour diagnostics and trajectory are unavailable -> ``None``).
* seeds 5007..5019 -- run in 3 chunks (4+4+5) with videos, each flushing its
  own ``episodes.json``.

All runs use identical evaluator arguments; each episode resets
``env.reset(seed=seed)``.  Note: CPU float reductions (OpenMP + lavapipe) make
the rollout *statistically* but not bit-wise reproducible, so a repeated seed
can land on a different closed-loop trajectory; 20 seeds are the sample unit.

Usage::

    python -m analysis.merge_eval --out outputs/eval/smolvla_stdfloor_20 \
        --parts outputs/eval/smolvla_stdfloor_20c_5007 ... \
        --log-episodes /root/eval_20a.log --log-videos outputs/eval/smolvla_stdfloor_20a/videos
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np

EP_RE = re.compile(r"^ep \d+/\d+ seed=(\d+) success=(\S+) score=([\d.]+) steps=(\d+)", re.M)


def _copy_video(src_dir: Path, out_dir: Path, seed: int, success: bool) -> bool:
    """Copy ep video from src_dir whether it is still named ep_XXXXX.mp4 or renamed."""
    names = [f"ep_{seed:05d}.mp4", f"success_ep_{seed:05d}.mp4", f"failure_ep_{seed:05d}.mp4"]
    for n in names:
        src = src_dir / n
        if src.exists():
            tag = "success" if success else "failure"
            shutil.copy2(src, out_dir / f"{tag}_ep_{seed:05d}.mp4")
            return True
    return False


def _log_only_record(seed: int, success: bool, score: float, steps: int) -> dict:
    grasp = score >= 5.0
    place = score >= 10.0
    return {
        "score": float(score),
        "raw_score": float(score),
        "success": bool(success),
        "stages": {"grasp": bool(grasp), "grasp_color": None,
                   "place": bool(place), "place_color": None},
        "grasp_success": bool(grasp),
        "place_success": bool(place),
        "grasp_color": None,
        "place_color": None,
        "retries": None,
        "steps": int(steps),
        "duration_s": float(steps) / 10.0,
        "seed": int(seed),
        "log_only": True,
    }


def _rate(values) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=[])
    ap.add_argument("--log-episodes", default=None, help="stdout log with 'ep i/N seed=...' lines")
    ap.add_argument("--log-videos", default=None, help="directory holding ep_XXXXX.mp4 for log-only seeds")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "videos").mkdir(exist_ok=True)

    first_meta = None
    by_seed: dict[int, dict] = {}
    wall = 0.0
    for p in map(Path, args.parts):
        d = json.loads((p / "episodes.json").read_text())
        if first_meta is None:
            first_meta = {k: d[k] for k in (
                "ckpt", "seed0", "replan", "seed_noise", "sampler", "domain_rand_eval")}
        wall += float(d["wall_time_s"])
        for r in d["per_episode"]:
            seed = int(r["seed"])
            assert seed not in by_seed, f"duplicate seed {seed}"
            by_seed[seed] = r
            _copy_video(p / "videos", out / "videos", seed, bool(r["success"]))

    if args.log_episodes:
        log = Path(args.log_episodes).read_text(errors="replace")
        for m in EP_RE.finditer(log):
            seed, succ, score, steps = int(m.group(1)), m.group(2) == "True", float(m.group(3)), int(m.group(4))
            if seed in by_seed:
                continue
            rec = _log_only_record(seed, succ, score, steps)
            by_seed[seed] = rec
            if args.log_videos:
                _copy_video(Path(args.log_videos), out / "videos", seed, succ)

    results = [by_seed[s] for s in sorted(by_seed)]
    assert results, "no episodes found"
    succ = np.array([r["success"] for r in results], float)
    scores = np.array([r["score"] for r in results], float)
    durations = np.array([r["duration_s"] for r in results], float)
    summary = dict(first_meta or {
        "ckpt": "/root/ckpt_smolvla_8k/checkpoints/008000/pretrained_model",
        "seed0": 5000, "replan": 8, "seed_noise": True, "sampler": "zeros",
        "domain_rand_eval": False,
    })
    summary.update({
        "episodes": len(results),
        "seed0": int(results[0]["seed"]),
        "seeds": [int(r["seed"]) for r in results],
        "success_rate": float(succ.mean()),
        "mean_score": float(scores.mean()),
        "std_score": float(scores.std()),
        "mean_duration_s": float(durations.mean()),
        "grasp_stage_success": _rate(r["grasp_success"] for r in results),
        "place_stage_success": _rate(r["place_success"] for r in results),
        "stage_rates": {
            k: _rate(r["stages"].get(k) for r in results)
            for k in ("grasp", "grasp_color", "place", "place_color")
        },
        "mean_retries": (float(np.mean([r["retries"] for r in results
                                        if r.get("retries") is not None]))
                         if any(r.get("retries") is not None for r in results) else None),
        "wall_time_s": round(wall, 1) if wall else None,
        "merged_from": [str(p) for p in args.parts],
        "log_only_seeds": [int(r["seed"]) for r in results if r.get("log_only")],
        "per_episode": results,
    })
    (out / "episodes.json").write_text(json.dumps(summary, indent=2))
    (out / "summary.json").write_text(
        json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2))
    print("seeds:", [int(r["seed"]) for r in results])
    print("scores:", [float(r["score"]) for r in results])


if __name__ == "__main__":
    main()
