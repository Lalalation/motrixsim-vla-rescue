"""Convert the HDF5 demonstration set into a LeRobot dataset (for SmolVLA / pi0).

The HDF5 files collected by ``data/collect.py`` are the source of truth; this
script turns them into the ``LeRobotDataset`` layout that ``lerobot-train``
consumes, so the training stage of ``scripts/run_all.sh`` can run from a clean
checkout without any manual preprocessing.

    python -m data.to_lerobot --src data/datasets/v2 \
        --out data/lerobot/stack_color_blocks_v2 \
        --repo-id local/stack_color_blocks_v2

Feature mapping
---------------
| HDF5             | LeRobot                  | notes                          |
| ---------------- | ------------------------ | ------------------------------ |
| images/front     | observation.images.front | HWC uint8 -> h264 video        |
| images/wrist     | observation.images.wrist | HWC uint8 -> h264 video        |
| proprio          | observation.state        | float32 (21,)                  |
| actions          | action                   | float32 (7,)                   |
| attrs.instruction| task                     | per-episode language string    |
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
from pathlib import Path

import h5py
import numpy as np

STATE_NAMES = ([f"joint_pos_{i}" for i in range(7)]
               + [f"joint_vel_{i}" for i in range(7)]
               + ["gripper_width"]
               + ["ee_x", "ee_y", "ee_z"]
               + ["ee_rotvec_x", "ee_rotvec_y", "ee_rotvec_z"])
ACTION_NAMES = ["dx", "dy", "dz", "dRx", "dRy", "dRz", "gripper"]


def build_features(img_h: int, img_w: int) -> dict:
    img = {"dtype": "video", "shape": (3, img_h, img_w),
           "names": ["channels", "height", "width"]}
    return {
        "observation.images.front": dict(img),
        "observation.images.wrist": dict(img),
        "observation.state": {"dtype": "float32", "shape": (21,), "names": STATE_NAMES},
        "action": {"dtype": "float32", "shape": (7,), "names": ACTION_NAMES},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/datasets/v2")
    ap.add_argument("--out", default="data/lerobot/stack_color_blocks_v2")
    ap.add_argument("--repo-id", default="local/stack_color_blocks_v2")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--vcodec", default="h264",
                    choices=["auto", "h264", "hevc", "libsvtav1"])
    ap.add_argument("--std-floor", type=float, default=0.05,
                    help="对 action / observation.state 的 std 设下限，避免近零方差维度被 z-score 放大"
                         "（0 表示不处理；见 analysis/norm_audit.md）")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    files = sorted(glob.glob(str(Path(args.src) / "episodes" / "*.hdf5")))
    if not files:
        raise SystemExit(f"no episodes under {args.src}/episodes")
    if args.max_episodes:
        files = files[: args.max_episodes]

    out = Path(args.out)
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"{out} exists (use --overwrite)")
        shutil.rmtree(out)

    with h5py.File(files[0], "r") as h:
        _, img_h, img_w, _ = h["images/front"].shape

    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        features=build_features(img_h, img_w),
        root=out,
        robot_type="panda",
        use_videos=True,
        vcodec=args.vcodec,
        image_writer_threads=4,
    )

    for i, path in enumerate(files):
        with h5py.File(path, "r") as h:
            front = np.asarray(h["images/front"])
            wrist = np.asarray(h["images/wrist"])
            state = np.asarray(h["proprio"], dtype=np.float32)
            action = np.asarray(h["actions"], dtype=np.float32)
            task = h.attrs.get("instruction", "Stack the yellow block on top of the orange block.")
        if isinstance(task, bytes):
            task = task.decode()
        n = min(len(front), len(state), len(action))
        for t in range(n):
            ds.add_frame({
                "observation.images.front": front[t],
                "observation.images.wrist": wrist[t],
                "observation.state": state[t],
                "action": action[t],
                "task": task,
            })
        ds.save_episode()
        if (i + 1) % 10 == 0 or i + 1 == len(files):
            print(f"[to_lerobot] {i + 1}/{len(files)} episodes", flush=True)

    ds.finalize()

    # --- 归一化修正 -------------------------------------------------------
    # 专家的转动动作与关节速度几乎恒定（std 1e-4~1e-5），MEAN_STD 归一化会把这些
    # 维度的幅度放大 10~1000 倍，既主导训练损失又把噪声灌进状态编码器。
    # 这里给 std 设下限；训练与评测读的是同一份 stats.json，因此两端一致。
    stats_path = out / "meta" / "stats.json"
    raised = []
    if args.std_floor > 0 and stats_path.exists():
        stats = json.loads(stats_path.read_text())
        for key in ("action", "observation.state"):
            if key not in stats:
                continue
            std = [float(v) for v in stats[key]["std"]]
            new = [max(v, args.std_floor) for v in std]
            raised += [f"{key}[{i}]:{std[i]:.6f}->{new[i]:.3f}"
                       for i in range(len(std)) if new[i] > std[i]]
            stats[key]["std"] = new
        stats_path.write_text(json.dumps(stats, indent=2))
        print(f"[to_lerobot] std floor {args.std_floor}: 抬高 {len(raised)} 个维度")
        for r in raised:
            print("   ", r)

    print(json.dumps({"out": str(out), "episodes": len(files), "img": [img_h, img_w],
                      "std_floored_dims": len(raised)}, indent=2))


if __name__ == "__main__":
    main()
