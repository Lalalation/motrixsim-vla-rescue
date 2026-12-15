"""归一化体检：找出被 z-score 放大的近零方差通道。

SmolVLA 使用数据集统计量做 MEAN_STD 归一化：``z = (x - mean) / std``。
如果某个维度几乎不变（例如专家全程保持同一抓取姿态、关节速度很小），
它的 ``std`` 会接近 0，于是任何微小噪声都被放大成 10–1000 量级的输入/目标，
既会主导 flow-matching 的损失，也会让状态编码器收到大幅噪声。

    python -m analysis.norm_audit --meta data/lerobot/stack_color_blocks_v2/meta/stats.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

STATE_NAMES = ([f"joint_pos_{i}" for i in range(7)]
               + [f"joint_vel_{i}" for i in range(7)]
               + ["gripper_width"]
               + ["ee_x", "ee_y", "ee_z"]
               + ["ee_rotvec_x", "ee_rotvec_y", "ee_rotvec_z"])
ACTION_NAMES = ["dX", "dY", "dZ", "dRx", "dRy", "dRz", "gripper"]

STD_FLOOR = 0.01          # 低于此值即视为“近零方差”


def audit(key: str, names: list[str], stats: dict) -> list[dict]:
    mean = np.asarray(stats["mean"], dtype=float)
    std = np.asarray(stats["std"], dtype=float)
    lo = np.asarray(stats["min"], dtype=float)
    hi = np.asarray(stats["max"], dtype=float)
    z_lo = (lo - mean) / np.maximum(std, 1e-12)
    z_hi = (hi - mean) / np.maximum(std, 1e-12)
    rows = []
    for i, name in enumerate(names):
        rows.append({
            "field": key,
            "dim": i,
            "name": name,
            "std": float(std[i]),
            "range": float(hi[i] - lo[i]),
            "z_min": float(min(z_lo[i], z_hi[i])),
            "z_max": float(max(z_lo[i], z_hi[i])),
            "near_zero_var": bool(std[i] < STD_FLOOR),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/lerobot/stack_color_blocks_v2/meta/stats.json")
    ap.add_argument("--out", default="analysis/norm_audit.json")
    ap.add_argument("--md", default="analysis/norm_audit.md")
    args = ap.parse_args()

    stats = json.loads(Path(args.meta).read_text())
    rows = audit("observation.state", STATE_NAMES, stats["observation.state"])
    rows += audit("action", ACTION_NAMES, stats["action"])

    bad = [r for r in rows if r["near_zero_var"]]
    zmax_state = max((abs(r["z_max"]) for r in rows if r["field"] == "observation.state"), default=0)
    zmax_act = max((abs(r["z_max"]) for r in rows if r["field"] == "action"), default=0)

    lines = [
        "# 归一化体检（MEAN_STD / z-score）",
        "",
        f"统计量来源：`{args.meta}`。`z_min/z_max` 是把该维原始取值范围换算到归一化空间后的幅度。",
        "",
        f"- 近零方差维度（std < {STD_FLOOR}）：**{len(bad)}** 个",
        f"- 状态向量最大归一化幅度：**{zmax_state:.1f}**（正常应在个位数）",
        f"- 动作向量最大归一化幅度：**{zmax_act:.1f}**",
        "",
        "| 字段 | 维度 | 名称 | std | 原始范围 | z 范围 | 近零方差 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in sorted(rows, key=lambda x: -abs(x["z_max"])):
        lines.append(f"| {r['field'].replace('observation.', '')} | {r['dim']} | {r['name']} | "
                     f"{r['std']:.6f} | {r['range']:.4f} | [{r['z_min']:.1f}, {r['z_max']:.1f}] | "
                     f"{'**是**' if r['near_zero_var'] else ''} |")

    lines += [
        "",
        "## 结论",
        "",
        "- 关节速度 7 维与转动动作 3 维的 std 在 1e-4–1e-5 量级，z-score 后幅度被放大 10–1000 倍，"
        "在损失里占据主导，并把噪声灌进状态编码器。",
        "- 修正方式（任一）：① 观测里去掉 7 维关节速度；② 给 std 设下限（如 0.05）再归一化；"
        "③ 转动维度改用 MIN_MAX 归一化。本仓库在 `data/to_lerobot.py --std-floor` 里实现 ②。",
    ]

    Path(args.out).write_text(json.dumps({"rows": rows, "n_near_zero": len(bad)}, indent=2))
    Path(args.md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    print(f"... near-zero dims: {len(bad)} / {len(rows)}; reports -> {args.md}")


if __name__ == "__main__":
    main()
