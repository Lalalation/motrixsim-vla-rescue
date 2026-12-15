"""Turn the ``lerobot_train.py`` log of the π0 LoRA run into loss.json + a figure.

``lerobot_train`` prints one summary every ``--log_freq`` steps on the same line as a
tqdm progress bar, e.g.::

    Training:  99%|...| 1975/2000 [01:14:01<00:56, 2.25s/step]INFO ... step:2K ... loss:0.194 ...

The step number is formatted with ``format_big_number`` (so several lines read ``2K``),
hence the step is taken from the tqdm counter + the phase offset instead.

Usage::

    python3 -m analysis.pi0_loss --log outputs/logs/pi0_train.log --offset 0 \
        --log outputs/logs/pi0_train_resume2.log --offset 2000 \
        --out outputs/runs/pi0_lora_r32
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

LOSS = re.compile(r"loss:([0-9.eE+-]+)")
GRDN = re.compile(r"grdn:([0-9.eE+-]+)")
LR = re.compile(r"lr:([0-9.eE+-]+)")
PROG = re.compile(r"\|\s*(\d+)/(\d+)\s*\[")


def parse(text: str, offset: int) -> list[dict]:
    rows = []
    for chunk in text.replace("\r", "\n").splitlines():
        if "loss:" not in chunk:
            continue
        m_loss, m_grdn, m_lr = LOSS.search(chunk), GRDN.search(chunk), LR.search(chunk)
        if not m_loss:
            continue
        # take the last tqdm counter on this line (it precedes the INFO block)
        prog = PROG.findall(chunk[: chunk.find("INFO")] if "INFO" in chunk else chunk)
        if prog:
            step = int(prog[-1][0]) + offset
        else:
            step = (len(rows) + 1) * 25 + offset
        rows.append({
            "step": step,
            "loss": float(m_loss.group(1)),
            "grdn": float(m_grdn.group(1)) if m_grdn else None,
            "lr": float(m_lr.group(1)) if m_lr else None,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="append", required=True)
    ap.add_argument("--offset", action="append", type=int, required=True)
    ap.add_argument("--out", default="outputs/runs/pi0_lora_r32")
    args = ap.parse_args()

    rows: list[dict] = []
    for path, off in zip(args.log, args.offset):
        p = Path(path)
        if p.exists():
            rows += parse(p.read_text(errors="replace"), off)
    # keep last occurrence per step, sorted
    dedup = {r["step"]: r for r in rows}
    rows = [dedup[k] for k in sorted(dedup)]
    if not rows:
        raise SystemExit("no loss lines found")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "loss.json").write_text(json.dumps({
        "train_loss": [r["loss"] for r in rows],
        "steps": [r["step"] for r in rows],
        "grad_norm": [r["grdn"] for r in rows],
        "lr": [r["lr"] for r in rows],
        "val_loss": [],
    }, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    step = [r["step"] for r in rows]
    loss = [r["loss"] for r in rows]
    ema, a = [], 0.8
    for y in loss:
        ema.append(y if not ema else a * ema[-1] + (1 - a) * y)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=160)
    ax.plot(step, loss, lw=0.8, color="#9aa4b2", label="batch loss")
    ax.plot(step, ema, lw=2.0, color="#2f6fd0", label="EMA (0.8)")
    ax.set_xlabel("training step")
    ax.set_ylabel("flow-matching loss")
    ax.set_title("π0 (pi0_base + LoRA r=32) on stack_color_blocks v2", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png")
    print(f"{len(rows)} points {step[0]}..{step[-1]}  loss {loss[0]:.3f} -> {loss[-1]:.3f}")
    print("wrote", out / "loss.json", "and", out / "loss_curve.png")


if __name__ == "__main__":
    main()
