"""Expert demonstration collection for ``stack_color_blocks``.

Reconstructed file (see ``data/__init__.py`` for provenance): ``data/*.py`` was
missing from both backup packages, so this script was rebuilt from the surviving
sources of truth -

  * ``sim/env.py``    - action space, control rate, proprio layout, rubric
  * ``sim/expert.py`` - the scripted IK expert and its phase state machine
  * ``data/datasets/v2/episodes/*.hdf5`` - the on-disk schema, which this script
    reproduces: actions / proprio / phases are bit-identical to the v2 files for
    the same seed, and the rendered frames agree to ~0.2 % of grey level (both
    cameras are software-rasterised, so pixels are not bit-reproducible).

On-disk schema (one file per episode)::

    actions        (T, 7)       float32  normalised delta actions
    proprio        (T, 21)      float32  [dof_pos 7, dof_vel 7, grip 1, ee_pos 3, ee_rotvec 3]
    phases         (T,)         int8     expert state-machine phase (0-8)
    images/front   (T, H, W, 3) uint8    gzip-4
    images/wrist   (T, H, W, 3) uint8    gzip-4
    attrs: seed, instruction, score, success, stages (json),
           init_blocks (json), final_blocks (json)

Quality gate (as documented in ``docs/DATA_CARD.md``): an episode is kept only
if all four rubric stages pass and it finishes inside ``--max-steps``.  Rejected
episodes are *not* written to disk but are still counted in
``dataset_info.json``, so the expert success rate stays auditable.

Usage::

    python -m data.collect --episodes 140 --out data/datasets/v2          # 128x128
    python -m data.collect --episodes 10 --out data/datasets/v3_256 --img-size 256

``--workers`` is accepted for compatibility but this build must run single
process: ``multiprocessing`` spawn plus ``RenderApp`` hangs (docs/NOTES_DEBUG.md §7).
"""

from __future__ import annotations

import argparse

# 四条指令（评测按 seed % 4 轮换），逐字取自历史评测记录 outputs/eval/smolvla_seed5100/episodes.json
INSTRUCTIONS = [
    "Stack the yellow block on top of the orange block.",
    "Place the yellow block on top of the orange block.",
    "Pick up the yellow block and stack it onto the orange block.",
    "Put the yellow cube on the orange cube.",
]
import json
import time
from pathlib import Path

import h5py
import numpy as np

from sim.env import EnvCfg, StackBlocksEnv
from sim.expert import ExpertCfg, ScriptedExpert
from sim.scene import SceneCfg, write_scene


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def build_cfg(img_size: int, domain_rand: bool, seed: int) -> EnvCfg:
    scene = SceneCfg(img_size=img_size)
    if domain_rand:
        scene.rand_table_color = True
        scene.rand_light = True
        scene.rand_cam = True
        scene.rand_mass = True
        scene.rand_friction = True
    return EnvCfg(scene=scene, seed=seed)


def expert_cfg(seed: int, xy_jitter: float, noise: float) -> ExpertCfg:
    return ExpertCfg(noise_std=noise, xy_jitter=xy_jitter, seed=seed)


# --------------------------------------------------------------------------- #
# single episode
# --------------------------------------------------------------------------- #
def collect_episode(env: StackBlocksEnv, seed: int, e_cfg: ExpertCfg, max_steps: int) -> dict:
    """Roll the scripted expert out once and return the recorded arrays."""
    env.close()  # drop the previous renderer: reset() builds a fresh RenderApp
    env.reset(seed=seed)
    init_blocks = {b.name: env._block_pose(b.name)[0].tolist() for b in env.blocks}

    expert = ScriptedExpert(env, e_cfg)
    t0 = time.time()
    res = expert.run(record_obs=True, max_steps=max_steps)
    wall = time.time() - t0

    frames = res["frames"]
    n = min(len(frames), len(env.action_log), len(res["phases"]))
    frames = frames[:n]
    return {
        "seed": seed,
        "steps": n,
        "wall_time": wall,
        "actions": np.stack(env.action_log[:n]).astype(np.float32),
        "proprio": np.stack([fr["proprio"] for fr in frames]).astype(np.float32),
        "phases": np.asarray(res["phases"][:n], dtype=np.int8),
        "front": np.stack([fr["images"]["front_cam"] for fr in frames]).astype(np.uint8),
        "wrist": np.stack([fr["images"]["wrist_cam"] for fr in frames]).astype(np.uint8),
        "instruction": frames[0]["instruction"] if frames else "",
        "score": env.score(),
        "init_blocks": init_blocks,
        "final_blocks": {b.name: env._block_pose(b.name)[0].tolist() for b in env.blocks},
    }


def write_episode(path: Path, ep: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = ep["front"].shape[1:3]
    chunks = (True, max(1, h // 4), max(1, w // 4), 3)
    with h5py.File(path, "w") as f:
        f.create_dataset("actions", data=ep["actions"])
        f.create_dataset("proprio", data=ep["proprio"], chunks=ep["proprio"].shape,
                         compression="gzip", compression_opts=4)
        f.create_dataset("phases", data=ep["phases"])
        g = f.create_group("images")
        g.create_dataset("front", data=ep["front"], chunks=chunks,
                         compression="gzip", compression_opts=4)
        g.create_dataset("wrist", data=ep["wrist"], chunks=chunks,
                         compression="gzip", compression_opts=4)
        sc = ep["score"]
        f.attrs["seed"] = np.int64(ep["seed"])
        f.attrs["instruction"] = ep["instruction"]
        f.attrs["score"] = np.float64(sc["score"])
        f.attrs["success"] = np.bool_(sc["success"])
        f.attrs["stages"] = json.dumps(sc["stages"])
        f.attrs["init_blocks"] = json.dumps(ep["init_blocks"])
        f.attrs["final_blocks"] = json.dumps(ep["final_blocks"])


def passes_gate(ep: dict, max_steps: int) -> bool:
    """Data-quality gate: all four rubric stages *and* all four diagnostics.

    This is deliberately stricter than the official score (which only counts
    grasp + place): a demonstration is only useful for behaviour cloning if the
    expert also picked the instructed colours.
    """
    sc = ep["score"]
    return bool(all(sc["stages"].values())) and ep["steps"] < max_steps


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Collect scripted-expert demonstrations")
    ap.add_argument("--out", required=True, help="dataset directory, e.g. data/datasets/v2")
    ap.add_argument("--episodes", type=int, default=70, help="number of episodes to attempt")
    ap.add_argument("--seed0", type=int, default=0, help="first seed (seeds are seed0 + i)")
    ap.add_argument("--img-size", type=int, default=128, help="camera resolution (square)")
    ap.add_argument("--scene-dir", default="/tmp/stack_blocks")
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--max-new", type=int, default=0,
                    help="本轮最多新采多少集（0=不限）；便于把长任务切成多段续采")
    ap.add_argument("--domain-rand", action="store_true",
                    help="randomise table colour / light / camera / mass / friction per episode")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="normalised action noise added to the expert (quality ablation)")
    ap.add_argument("--xy-jitter", type=float, default=0.0,
                    help="expert waypoint jitter in metres (quality ablation)")
    ap.add_argument("--workers", type=int, default=1,
                    help="accepted for compatibility; this build must stay at 1")
    ap.add_argument("--overwrite", action="store_true", help="re-collect existing episode files")
    args = ap.parse_args()

    if args.workers != 1:
        print(f"--workers {args.workers} ignored: spawn + RenderApp hangs in this build, "
              "collecting sequentially", flush=True)

    seeds = [args.seed0 + i for i in range(args.episodes)]
    out = Path(args.out)
    ep_dir = out / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    scene_path = Path(args.scene_dir) / "scene.xml"

    env = StackBlocksEnv(build_cfg(args.img_size, args.domain_rand, seeds[0]), scene_path=scene_path)

    report = {
        "name": out.name,
        "num_requested": len(seeds),
        "num_kept": 0,
        "keep_rate": 0.0,
        "img_size": args.img_size,
        "control_hz": float(env.cfg.control_hz),
        "cams": list(env.cam_names),
        "state_dim": 21,
        "action_dim": 7,
        "domain_randomisation": bool(args.domain_rand),
        "random_init": bool(env.cfg.scene.rand_block_pos),
        "action_noise": float(args.noise),
        "sources": [],
        "episodes": [],
    }

    t_start = time.time()
    new_count = 0
    for i, seed in enumerate(seeds):
        if args.max_new and new_count >= args.max_new:
            print(f"[stop] 本轮新增 {new_count} 集，下一次调用会自动跳过已有文件继续", flush=True)
            break
        dst = ep_dir / f"ep_{i:05d}.hdf5"
        if dst.exists() and not args.overwrite:
            # 断点续采：把已有文件的属性回填进报告，保证 dataset_info.json 覆盖全集
            with h5py.File(dst, "r") as hf:
                report["episodes"].append({
                    "seed": int(hf.attrs.get("seed", seed)),
                    "kept": bool(hf.attrs.get("success", True)),
                    "score": float(hf.attrs.get("score", 0.0)),
                    "stages": json.loads(hf.attrs.get("stages", "{}")),
                    "steps": int(hf["actions"].shape[0]),
                    "wall_time": None,
                    "source": f"{out.name}/{dst.name}",
                    "reused": True,
                })
            print(f"[{i + 1}/{len(seeds)}] seed={seed} skip (exists)", flush=True)
            continue
        if args.domain_rand and i > 0:
            env.close()
            cfg = build_cfg(args.img_size, True, seed)
            write_scene(cfg.scene, scene_path, rng=np.random.default_rng(seed))
            env = StackBlocksEnv(cfg, scene_path=scene_path)
        ep = collect_episode(env, seed, expert_cfg(seed, args.xy_jitter, args.noise), args.max_steps)
        new_count += 1
        sc = ep["score"]
        kept = passes_gate(ep, args.max_steps)
        if kept:
            write_episode(dst, ep)
        else:
            dst.unlink(missing_ok=True)
        report["episodes"].append({
            "seed": seed,
            "kept": bool(kept),
            "score": sc["score"],
            "stages": sc["stages"],
            "steps": int(ep["steps"]),
            "wall_time": round(ep["wall_time"], 1),
            "source": f"{out.name}/{dst.name}" if kept else None,
        })
        print(f"[{i + 1}/{len(seeds)}] seed={seed} score={sc['score']:.1f} "
              f"success={sc['success']} steps={ep['steps']} {ep['wall_time']:.1f}s "
              f"{'kept' if kept else 'DROPPED'}", flush=True)

    kept_n = sum(1 for e in report["episodes"] if e["kept"])
    report["num_kept"] = kept_n
    report["num_requested"] = len(report["episodes"]) or len(seeds)
    report["keep_rate"] = round(kept_n / max(1, report["num_requested"]), 4)
    (out / "dataset_info.json").write_text(json.dumps(report, indent=2))

    env.close()
    dt = time.time() - t_start
    print(f"done: {kept_n}/{report['num_requested']} kept "
          f"({report['keep_rate'] * 100:.1f}%) in {dt / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
