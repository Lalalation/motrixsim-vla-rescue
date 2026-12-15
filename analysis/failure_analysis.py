"""Classify evaluation failures and draw trajectory / category figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CATEGORIES = {
    "grasp_miss": "抓空：夹爪在方块附近闭合但未建立抓持",
    "wrong_color": "抓错颜色：抓取了干扰块",
    "drop_in_transit": "搬运中掉落",
    "topple": "叠放倾倒/滑落",
    "offset_miss": "对准偏差：落在支撑块旁边",
    "timeout": "超时未完成",
    "ok": "成功",
}


def classify(ep: dict, size: float = 0.042) -> str:
    if ep["success"]:
        return "ok"
    st = ep["stages"]
    fin = ep.get("final_blocks", {})
    y = np.asarray(fin.get("block_yellow", [0, 0, 0]))
    o = np.asarray(fin.get("block_orange", [0, 0, 0]))
    dxy = float(np.linalg.norm(y[:2] - o[:2]))
    if not st["grasp"]:
        return "grasp_miss"
    if not st["grasp_color"]:
        return "wrong_color"
    if not st["place"]:
        if y[2] > o[2] + 0.6 * size:            # still up high -> never released / stuck
            return "timeout"
        if y[2] < o[2] + 0.4 * size and dxy < 3 * size:
            return "offset_miss" if dxy > 0.5 * size else "topple"
        return "drop_in_transit"
    return "timeout"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="outputs/eval/minivla/episodes.json")
    ap.add_argument("--out", default="docs/FAILURES.md")
    ap.add_argument("--compare", default="",
                    help="comma-separated name=path pairs, e.g. minivla=outputs/eval/minivla/episodes.json,v3=...")
    args = ap.parse_args()

    src = Path(args.eval)
    if not src.exists():
        print(f"{src} missing - run eval first")
        return
    data = json.loads(src.read_text())
    eps = data["per_episode"]
    for ep in eps:
        ep["category"] = classify(ep)

    counts: dict[str, int] = {}
    for ep in eps:
        counts[ep["category"]] = counts.get(ep["category"], 0) + 1

    # ---- figure: category histogram + example trajectories
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    keys = [k for k in CATEGORIES if counts.get(k)]
    ax[0].bar([CATEGORIES[k] for k in keys], [counts[k] for k in keys],
              color=["#4c9f70" if k == "ok" else "#c0504d" for k in keys])
    ax[0].set_ylabel("#episodes")
    ax[0].set_title(f"outcomes (n={len(eps)})")
    ax[0].tick_params(axis="x", rotation=35, labelsize=7)

    for ep, style in [(next((e for e in eps if e["success"]), None), dict(color="#4c9f70", lw=2)),
                      (next((e for e in eps if not e["success"]), None), dict(color="#c0504d", lw=1.4))]:
        if ep is None or not ep.get("ee_path"):
            continue
        p = np.asarray(ep["ee_path"])
        ax[1].plot(p[:, 0], p[:, 1], **style,
                   label=("success" if ep["success"] else "failure") + f" #{ep['seed']}")
    ax[1].set_xlabel("x [m]")
    ax[1].set_ylabel("y [m]")
    ax[1].set_title("end-effector path (top view)")
    ax[1].axis("equal")
    ax[1].legend(fontsize=7)

    out_png = Path("docs/figures/failures.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    lines = ["# 失败案例分析", "",
             f"评测来源：`{src}`（{len(eps)} 回合，种子 {data['seed0']}–{data['seed0']+len(eps)-1}）", "",
             "## 分类统计", "", "| 类别 | 数量 | 说明 |", "| --- | --- | --- |"]
    for k in CATEGORIES:
        if counts.get(k):
            lines.append(f"| `{k}` | {counts[k]} | {CATEGORIES[k]} |")
    lines += ["", f"![failures](figures/failures.png)", "", "## 逐回合明细", "",
              "| seed | 判定 | 得分 | 步数 | 末态黄块 | 末态橙块 | Δxy |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for ep in eps:
        fin = ep.get("final_blocks", {})
        y = np.asarray(fin.get("block_yellow", [0, 0, 0]))
        o = np.asarray(fin.get("block_orange", [0, 0, 0]))
        lines.append(
            f"| {ep['seed']} | {ep['category']} | {ep['score']:.1f} | {ep['steps']} | "
            f"({y[0]:.3f}, {y[1]:.3f}, {y[2]:.3f}) | ({o[0]:.3f}, {o[1]:.3f}, {o[2]:.3f}) | "
            f"{np.linalg.norm(y[:2]-o[:2])*1000:.0f} mm |")
    # ---- optional cross-policy comparison section
    if args.compare:
        pairs = [kv.split("=", 1) for kv in args.compare.split(",") if "=" in kv]
        rows, agg = [], {}
        for name, path in pairs:
            q = Path(path)
            if not q.exists():
                continue
            d = json.loads(q.read_text())["per_episode"]
            c = {}
            for ep in d:
                cat = classify(ep)
                c[cat] = c.get(cat, 0) + 1
            agg[name] = c
            rows.append({"name": name, "n": len(d), **{k: c.get(k, 0) for k in CATEGORIES}})
        if rows:
            lines += ["", "## 跨模型失败类型对比", "",
                      "| 模型 | 回合数 | " + " | ".join(f"`{k}`" for k in CATEGORIES) + " |",
                      "| --- | --- | " + " | ".join(["---"] * len(CATEGORIES)) + " |"]
            for r in rows:
                lines.append(f"| {r['name']} | {r['n']} | " +
                             " | ".join(str(r.get(k, 0)) for k in CATEGORIES) + " |")

    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out} and {out_png}")


if __name__ == "__main__":
    main()
