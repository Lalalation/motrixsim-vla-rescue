"""Pull the SmolVLA training curve out of the lerobot log and plot it.

``lerobot-train`` prints one summary block every ``--log_freq`` steps, glued to a
tqdm progress bar on the same line:

    INFO ... ot_train.py:435 step:1K smpl:18K ep:206 epch:1.49 loss:0.036 ...

so the parser anchors on the last ``INFO`` on a line and reads the key/value
pairs after it.  Outputs a CSV (raw numbers, for the report) and a PNG
(docs/figures/loss_smolvla.png, embedded by the deliverables).

Run with the system python (it is the only interpreter on the CPU box that has
matplotlib installed):

    python3 -m analysis.loss_curve --log outputs/logs/train_smolvla_v2.log
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

PAIR = re.compile(r"([A-Za-z_]+):([^\s]+)")
MULT = {"K": 1e3, "M": 1e6, "B": 1e9}


def num(s: str) -> float:
    """``1K`` -> 1000.0, ``9.6e-05`` -> 9.6e-05."""
    if s and s[-1] in MULT:
        return float(s[:-1]) * MULT[s[-1]]
    return float(s)


def parse(log: Path) -> list[dict]:
    rows = []
    for line in log.read_text(errors="replace").splitlines():
        if "loss:" not in line or "step:" not in line:
            continue
        tail = line[line.rfind("INFO"):] if "INFO" in line else line
        kv = {}
        for k, v in PAIR.findall(tail):
            try:
                kv[k] = num(v)
            except ValueError:
                continue
        if {"step", "loss"} <= kv.keys():
            rows.append(kv)
    # a resumed run may repeat a step; keep the last write per step
    dedup = {}
    for r in rows:
        dedup[int(r["step"])] = r
    return [dedup[k] for k in sorted(dedup)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="outputs/logs/train_smolvla_v2.log")
    ap.add_argument("--csv", default="outputs/smolvla_v2/loss.csv")
    ap.add_argument("--png", default="docs/figures/loss_smolvla.png")
    ap.add_argument("--title", default="SmolVLA fine-tune on stack_color_blocks (v2)")
    args = ap.parse_args()

    rows = parse(Path(args.log))
    if not rows:
        raise SystemExit(f"no loss lines in {args.log}")
    keys = ["step", "loss", "grdn", "lr", "ep", "epch"]
    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([k for k in keys if k in rows[0]])
        for r in rows:
            w.writerow([r.get(k, "") for k in keys if k in rows[0]])

    step = [r["step"] for r in rows]
    loss = [r["loss"] for r in rows]
    # exponential moving average: the raw curve is noisy at batch 16
    ema, a = [], 0.9
    for y in loss:
        ema.append(y if not ema else a * ema[-1] + (1 - a) * y)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=160)
    ax.plot(step, loss, lw=0.8, color="#9aa4b2", label="batch loss")
    ax.plot(step, ema, lw=2.0, color="#2f6fd0", label="EMA (0.9)")
    ax.set_xlabel("training step")
    ax.set_ylabel("flow-matching loss")
    ax.set_title(args.title, fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    png = Path(args.png)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png)

    print(f"{len(rows)} points  {step[0]}..{step[-1]} steps")
    print(f"loss {loss[0]:.4f} -> {loss[-1]:.4f}   ema {ema[0]:.4f} -> {ema[-1]:.4f}")
    print(f"wrote {csv_path} and {png}")


if __name__ == "__main__":
    main()
