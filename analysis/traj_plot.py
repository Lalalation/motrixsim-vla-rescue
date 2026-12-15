"""Top-down end-effector trajectory replay for a 20-episode eval run.

Reads ``outputs/eval/<run>/episodes.json`` (written by ``eval/run_eval.py``) and
draws every episode's EE path in the table plane, coloured by outcome, with the
final block positions of each episode shown as markers. This is the static
counterpart of the per-episode mp4s: it makes the systematic failure mode
(policy stalls before the orange block) visible at a glance.

    python3 -m analysis.traj_plot --run outputs/eval/smolvla --out docs/figures/traj_smolvla.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLOCK_COLORS = {"block_yellow": "#e8c33a", "block_orange": "#e8722a", "block_blue": "#3878c8"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/eval/smolvla")
    ap.add_argument("--out", default="docs/figures/traj_smolvla.png")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    data = json.loads((Path(args.run) / "episodes.json").read_text())
    eps = data["per_episode"]
    title = args.title or f"EE trajectory replay - {Path(args.run).name} ({len(eps)} episodes)"

    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=140)
    n_ok = 0
    for r in eps:
        path = r.get("ee_path") or []
        if len(path) < 2:
            continue
        xy = [(p[0], p[1]) for p in path]
        done = bool(r["success"])
        n_ok += done
        ax.plot(*zip(*xy), lw=1.2, alpha=0.75,
                color="#2a9d8f" if done else "#c94f4f",
                label="success" if done and n_ok == 1 else ("failure" if not done and n_ok == 0 else None))
        ax.plot(xy[-1][0], xy[-1][1], "o", ms=3,
                color="#2a9d8f" if done else "#c94f4f")

    blocks = eps[0].get("final_blocks") or {}
    for name, pos in blocks.items():
        ax.plot(pos[0], pos[1], "s", ms=11, color=BLOCK_COLORS.get(name, "#888"),
                markeredgecolor="black", markeredgewidth=0.6, label=name.replace("block_", ""))

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"{title}\nsuccess {n_ok}/{len(eps)}")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), fontsize=8, loc="best")
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"[traj] {len(eps)} episodes -> {out} (success {n_ok})")


if __name__ == "__main__":
    main()
