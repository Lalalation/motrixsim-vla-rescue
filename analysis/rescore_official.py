"""Re-score every recorded evaluation under the official Table30 rubric.

The task page defines exactly two criteria::

    5 points: Grasp a block correctly.
    5 points: Place the grasped block on top of another block.

so ``score = 5*[grasp] + 5*[place]`` and ``success = grasp and place``.  Earlier
runs of this project used a stricter internal rubric (2.5 x 4 stages plus a
0.5-per-retry penalty).  Every ``episodes.json`` stores the four stage flags, so
the historical numbers can be recomputed instead of re-simulated.

    python -m analysis.rescore_official                    # -> analysis/official_rescore.{json,md}
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def official(ep: dict) -> tuple[float, bool]:
    st = ep["stages"]
    score = 5.0 * bool(st["grasp"]) + 5.0 * bool(st["place"])
    return score, bool(st["grasp"] and st["place"])


def legacy(ep: dict) -> float:
    st = ep["stages"]
    raw = 2.5 * sum(bool(st[k]) for k in ("grasp", "grasp_color", "place", "place_color"))
    return max(0.0, raw - 0.5 * ep.get("retries", 0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="outputs/eval")
    ap.add_argument("--out", default="analysis/official_rescore.json")
    ap.add_argument("--md", default="analysis/official_rescore.md")
    args = ap.parse_args()

    rows = []
    for p in sorted(glob.glob(str(Path(args.eval) / "*" / "episodes.json"))):
        d = json.loads(Path(p).read_text())
        per = d.get("per_episode") or []
        if not per:
            continue
        off = [official(e) for e in per]
        scores = np.asarray([s for s, _ in off])
        succ = np.asarray([s for _, s in off])
        rows.append({
            "run": Path(p).parent.name,
            "ckpt": d.get("ckpt"),
            "seed0": d.get("seed0"),
            "episodes": len(per),
            "official_success_rate": float(succ.mean()),
            "official_score_mean": float(scores.mean()),
            "official_score_std": float(scores.std()),
            "legacy_score_mean": float(np.mean([legacy(e) for e in per])),
            "grasp_rate": float(np.mean([bool(e["stages"]["grasp"]) for e in per])),
            "place_rate": float(np.mean([bool(e["stages"]["place"]) for e in per])),
            "grasp_color_rate": float(np.mean([bool(e["stages"]["grasp_color"]) for e in per])),
            "place_color_rate": float(np.mean([bool(e["stages"]["place_color"]) for e in per])),
            "mean_duration_s": float(np.mean([e.get("duration_s", 0) for e in per])),
            "mean_retries": float(np.mean([e.get("retries", 0) for e in per])),
        })

    rows.sort(key=lambda r: (-r["official_success_rate"], -r["official_score_mean"]))
    Path(args.out).write_text(json.dumps(rows, indent=2))

    lines = [
        "# 官方口径重算（Grasp 5 + Place 5）",
        "",
        "分数与 SR 只用官方两项；颜色正确性与重试次数仅作诊断。",
        "旧口径（2.5×4 阶段 − 0.5×重试）列在最后一列，便于和历史表格对照。",
        "",
        "| 模型 | 回合 | SR（官方） | 平均分（官方） | 抓取率 | 叠放率 | 抓对颜色 | 叠对颜色 | 平均时长 | 旧口径均分 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['episodes']} | {r['official_success_rate']:.0%} | "
            f"{r['official_score_mean']:.2f} ± {r['official_score_std']:.2f} | "
            f"{r['grasp_rate']:.0%} | {r['place_rate']:.0%} | {r['grasp_color_rate']:.0%} | "
            f"{r['place_color_rate']:.0%} | {r['mean_duration_s']:.1f} s | "
            f"{r['legacy_score_mean']:.2f} |")

    best = [r for r in rows if r["run"].startswith("smolvla")]
    if best:
        lines += ["", "开源基线（SmolVLA）：" + "，".join(
            f"{r['run']} SR {r['official_success_rate']:.0%} / 均分 {r['official_score_mean']:.2f}"
            for r in best) + "。"]
    internal = [r for r in rows if r["run"] in {"minivla", "big70", "v2", "v3"}]
    if internal:
        lines.append("内部对照（自研 MiniVLA，不计入开源基线判定）：" + "，".join(
            f"{r['run']} SR {r['official_success_rate']:.0%} / 均分 {r['official_score_mean']:.2f}"
            for r in internal) + "。")

    Path(args.md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
