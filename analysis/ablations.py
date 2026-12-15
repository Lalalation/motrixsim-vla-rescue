"""Ablations: baselines, data volume, expert quality, language grounding.

Every experiment trains a model from scratch on a (subset of a) dataset and is
evaluated with the same RoboChallenge-style protocol, writing one
``summary.json`` per run under ``outputs/ablations/<name>/``.

    python -m analysis.ablations --list
    python -m analysis.ablations --stage train --jobs 2 --steps 2000
    python -m analysis.ablations --stage eval  --jobs 2 --eval-eps 8

Runs can be split over several processes (``--jobs``) because the CPU has spare
cores and a single run only uses two threads.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def env_for(threads: int) -> dict:
    env = dict(os.environ)
    env.setdefault("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.json")
    env.setdefault("WGPU_BACKEND", "vulkan")
    env["PYTHONPATH"] = str(ROOT)
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    return env


def experiments(eval_eps: int, steps: int) -> list[dict]:
    exps = []

    # 1) baselines / model components on the full dataset
    for kind, name, tag in [
        ("minivla", "base_minivla", "full MiniVLA (vision + language + flow matching)"),
        ("bc_l1", "base_bc_l1", "flow matching -> plain L1 regression"),
        ("bc_proprio", "base_bc_proprio", "vision removed (proprio only)"),
    ]:
        exps.append(dict(name=name, model=kind, data="data/datasets/v1", steps=steps,
                         extra=[], eval_eps=eval_eps, family="baselines", desc=tag))

    # 2) data volume
    for n, tag in [(18, "data_25pct")]:
        exps.append(dict(name=tag, model="minivla", data="data/datasets/v1", steps=steps,
                         extra=["--max-episodes", str(n)], eval_eps=eval_eps,
                         family="data", desc=f"{n} episodes"))

    # 3) expert quality: temporally-correlated action noise injected into v1
    exps.append(dict(name="expert_degraded", model="minivla", data="data/datasets/v1_degraded",
                     steps=steps, extra=[], eval_eps=eval_eps, family="expert_quality",
                     desc="action noise sigma=0.20 on every demo"))

    # 4) language grounding: instructions shuffled across episodes
    exps.append(dict(name="lang_shuffled", model="minivla", data="data/datasets/v1",
                     steps=steps, extra=["--shuffle-language"], eval_eps=eval_eps,
                     family="language", desc="instruction/behaviour pairing destroyed"))
    return exps


def launch(cmd: list[str], log: Path, threads: int) -> subprocess.Popen:
    log.parent.mkdir(parents=True, exist_ok=True)
    f = log.open("w")
    print("  $", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, cwd=ROOT, env=env_for(threads), stdout=f,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


def drain(queue: list[tuple[str, subprocess.Popen, Path]], jobs: int):
    """Keep at most ``jobs`` processes running; return names that failed."""
    failed = []
    while len(queue) > jobs:
        name, proc, log = queue.pop(0)
        rc = proc.wait()
        print(f"  [{'ok ' if rc == 0 else 'FAIL'}] {name} (rc={rc}, log={log})", flush=True)
        if rc != 0:
            failed.append(name)
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="family name filter")
    ap.add_argument("--name", default=None, help="single experiment name")
    ap.add_argument("--stage", default="all", choices=["train", "eval", "all"])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-eps", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    exps = experiments(args.eval_eps, args.steps)
    if args.list:
        for e in exps:
            print(f"{e['family']:16s} {e['name']:16s} {e['model']:12s} "
                  f"{e['data']:26s} {e['desc']}")
        return
    if args.only:
        exps = [e for e in exps if e["family"] == args.only]
    if args.name:
        exps = [e for e in exps if e["name"] == args.name]

    queue: list[tuple[str, subprocess.Popen, Path]] = []
    failed: list[str] = []
    for e in exps:
        out = ROOT / "outputs" / "ablations" / e["name"]
        data = ROOT / e["data"]
        if not (data / "episodes").exists():
            print(f"[skip] {e['name']}: dataset {e['data']} missing", flush=True)
            continue
        if args.stage in ("train", "all"):
            if (out / "train" / "ckpt_best.pt").exists():
                print(f"[skip] {e['name']}: checkpoint exists", flush=True)
            else:
                print(f"[run ] {e['name']}: train {e['model']} on {e['data']} "
                      f"({e['steps']} steps)", flush=True)
                cmd = [PY, "-u", "train.py", "--data", e["data"], "--model", e["model"],
                       "--steps", str(e["steps"]), "--batch", "32", "--threads", str(args.threads),
                       "--val-every", "250", "--log-every", "100", "--out", str(out / "train"),
                       *e["extra"]]
                queue.append((e["name"], launch(cmd, out / "train.log", args.threads), out))
                failed += drain(queue, args.jobs)
        if args.stage in ("eval", "all"):
            if (out / "eval" / "summary.json").exists():
                print(f"[skip] {e['name']}: evaluated", flush=True)
                continue
            ckpt = out / "train" / "ckpt_best.pt"
            if not ckpt.exists():
                print(f"[skip] {e['name']}: no checkpoint for eval", flush=True)
                continue
            print(f"[run ] {e['name']}: eval {e['eval_eps']} episodes", flush=True)
            cmd = [PY, "-u", "-m", "eval.run_eval", "--ckpt", str(ckpt),
                   "--episodes", str(e["eval_eps"]), "--out", str(out / "eval"),
                   "--seed0", "7000", "--threads", str(args.threads)]
            queue.append((e["name"], launch(cmd, out / "eval.log", args.threads), out))
            failed += drain(queue, args.jobs)
    while queue:
        name, proc, log = queue.pop(0)
        rc = proc.wait()
        print(f"  [{'ok ' if rc == 0 else 'FAIL'}] {name} (rc={rc})", flush=True)
        if rc != 0:
            failed.append(name)
    print("ablations done", "| failed:", failed if failed else "none")


if __name__ == "__main__":
    main()
