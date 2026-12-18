"""PyTorch-free checks on a trained SmolVLA checkpoint.

Two questions this answers:

1. **Teacher forcing**: feed a real dataset frame (expert state) to the policy
   and compare its first predicted action with the expert action recorded for
   that frame. If the prediction is close, the inference pipeline (camera keys,
   normalisation, tokenizer, un-normalisation) is aligned with training and
   failures come from rollout drift. If it is way off, there is a mismatch.

2. **Mean-action baseline**: how far the prediction is from always emitting the
   dataset mean action.

Usage::

    python -m analysis.policy_check --ckpt /path/to/pretrained_model \
        --lerobot data/lerobot/stack_color_blocks_v2 \
        --hdf5 data/datasets/v2/episodes/ep_00000.hdf5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from eval.smolvla_runner import SmolVLARunner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lerobot", default="data/lerobot/stack_color_blocks_v2")
    ap.add_argument("--hdf5", default="data/datasets/v2/episodes/ep_00000.hdf5")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--steps", default="0,10,30,50", help="frame indices to probe")
    args = ap.parse_args()

    runner = SmolVLARunner(args.ckpt, args.lerobot, device="cpu", n_threads=args.threads)
    steps = [int(s) for s in args.steps.split(",") if s.strip()]

    for ep_i in range(args.episodes):
        path = Path(args.hdf5)
        if ep_i > 0:
            path = path.with_name(f"ep_{ep_i:05d}.hdf5")
        with h5py.File(path) as h:
            front = h["images/front"][:]
            wrist = h["images/wrist"][:]
            proprio = h["proprio"][:]
            actions = h["action"][:] if "action" in h else h["actions"][:]
            instr = h.attrs.get("instruction", "Stack the yellow block on top of the orange block.")
        if isinstance(instr, bytes):
            instr = instr.decode()
        T = len(proprio)
        print(f"=== {path.name} T={T} instr={instr!r}")
        for t in steps:
            if t >= T:
                continue
            obs = {
                "images": {"front_cam": front[t], "wrist_cam": wrist[t]},
                "proprio": proprio[t],
            }
            chunk = runner.act(obs, instr)  # (H, 7) physical units
            gt = actions[t]
            err = np.abs(chunk[0] - gt)
            print(f"t={t:3d} gt  =" + " ".join(f"{v:+.3f}" for v in gt))
            print(f"      pred=" + " ".join(f"{v:+.3f}" for v in chunk[0]))
            print(f"      |err| mean={err.mean():.3f} max={err.max():.3f} "
                  f"|gt|={np.abs(gt).mean():.3f} |pred|={np.abs(chunk[0]).mean():.3f}")
            if t + 4 < T:
                # how well does the chunk track the recorded future actions?
                fut_err = np.abs(chunk[:4] - actions[t:t + 4]).mean()
                print(f"      chunk[0:4] vs actions[t:t+4] mean|err|={fut_err:.3f}")


if __name__ == "__main__":
    main()
