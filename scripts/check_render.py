"""Environment self-check: physics, cameras, IK and a scripted grasp smoke test."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim.env import EnvCfg, StackBlocksEnv  # noqa: E402
from sim.expert import ExpertCfg, ScriptedExpert  # noqa: E402
from sim.scene import SceneCfg  # noqa: E402


def main():
    print("[check] building scene ...")
    env = StackBlocksEnv(EnvCfg(render=True, seed=0, scene=SceneCfg(img_size=128)))
    obs, info = env.reset(seed=0)
    h, w, c = obs["images"]["front_cam"].shape
    assert (h, w, c) == (128, 128, 3), obs["images"]["front_cam"].shape
    assert obs["proprio"].shape == (21,), obs["proprio"].shape
    print(f"[check] cameras ok  front={obs['images']['front_cam'].shape} "
          f"wrist={obs['images']['wrist_cam'].shape}")

    t0 = time.time()
    out = ScriptedExpert(env, ExpertCfg(seed=0)).run()
    score = env.score()
    dt = time.time() - t0
    print(f"[check] scripted episode: steps={out['steps']} success={score['success']} "
          f"score={score['score']} ({dt:.1f}s)")
    env.close()
    if not score["success"]:
        print("[check] WARNING: the scripted expert failed on seed 0 - check physics settings")
        return 1
    print("[check] all good")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
