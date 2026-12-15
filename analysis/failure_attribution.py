"""Failure attribution: where does a rollout diverge from the expert demo?

For every evaluated episode we have the commanded end-effector path
(``ee_path`` in ``outputs/eval/*/episodes.json``).  The expert HDF5 episodes
store the same signal in ``proprio[:, 15:18]``.  Comparing the two answers the
one question that matters for a 0 % success rate:

    does the policy never reach the block, or does it reach it and fail later?

Outputs a JSON blob plus a Markdown table under ``analysis/``.

    python -m analysis.failure_attribution \
        --eval outputs/eval --data data/datasets/v2/episodes
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import h5py
import numpy as np

TABLE_HEIGHT = 0.40
BLOCK_SIZE = 0.021
BLOCK_Z = TABLE_HEIGHT + BLOCK_SIZE          # resting centre height of a cube
APPROACH_RADIUS = 0.03                       # env's attach radius (env._attach_candidates)
REACH_RADIUS = 0.05                          # "got close-ish" gate used below
TARGET, BASE = "block_yellow", "block_orange"
EE_SLICE = slice(15, 18)                     # proprio layout: dof 7+7, grip 1, ee 3, rotvec 3


# --------------------------------------------------------------------------- #
# expert reference
# --------------------------------------------------------------------------- #
def expert_reference(data_dir: str, limit: int | None = None) -> dict:
    files = sorted(glob.glob(str(Path(data_dir) / "*.hdf5")))
    if limit:
        files = files[:limit]
    min_xy, min_3d, t_reach, z_min, end_dxy = [], [], [], [], []
    for p in files:
        with h5py.File(p, "r") as f:
            ee = f["proprio"][:, EE_SLICE].astype(np.float64)
            init = json.loads(f.attrs["init_blocks"])
            tgt = np.asarray(init[TARGET], dtype=np.float64)
        dxy = np.hypot(ee[:, 0] - tgt[0], ee[:, 1] - tgt[1])
        min_xy.append(float(dxy.min()))
        min_3d.append(float(np.linalg.norm(ee - tgt, axis=1).min()))
        idx = np.argmax(dxy < APPROACH_RADIUS)
        t_reach.append(int(idx) if dxy.min() < APPROACH_RADIUS else -1)
        z_min.append(float(ee[:, 2].min()))
        end_dxy.append(float(dxy[-1]))
    return {
        "n": len(files),
        "min_xy_median": float(np.median(min_xy)),
        "min_xy_p95": float(np.percentile(min_xy, 95)),
        "min_3d_median": float(np.median(min_3d)),
        "z_min_median": float(np.median(z_min)),
        "t_reach_median": float(np.median([t for t in t_reach if t >= 0] or [-1])),
        "reach_rate": float(np.mean([t >= 0 for t in t_reach])),
        "raw": {"min_xy": min_xy, "t_reach": t_reach},
    }


# --------------------------------------------------------------------------- #
# policy episodes
# --------------------------------------------------------------------------- #
def analyse_episode(rec: dict) -> dict:
    ee = np.asarray(rec["ee_path"], dtype=np.float64)
    blocks = rec.get("final_blocks") or {}
    out = {
        "seed": rec["seed"],
        "score": rec["score"],
        "success": rec["success"],
        "stages": rec["stages"],
        "steps": rec["steps"],
        "grasped": bool(rec["stages"]["grasp"]),
        "placed": bool(rec["stages"]["place"]),
    }
    if TARGET in blocks and BASE in blocks:
        tgt = np.asarray(blocks[TARGET], dtype=np.float64)
        org = np.asarray(blocks[BASE], dtype=np.float64)
        # the block only leaves the table when it is actually carried, so the
        # final pose is a valid stand-in for the initial one otherwise
        out["block_moved"] = bool(abs(tgt[2] - BLOCK_Z) > 0.01)
        dxy = np.hypot(ee[:, 0] - tgt[0], ee[:, 1] - tgt[1])
        d3d = np.linalg.norm(ee - tgt, axis=1)
        out["min_xy_to_target"] = float(dxy.min())
        out["min_xy_step"] = int(np.argmin(dxy))
        out["end_xy_to_target"] = float(dxy[-1])
        out["min_3d_to_target"] = float(d3d.min())
        out["end_xy_to_base"] = float(np.hypot(ee[-1, 0] - org[0], ee[-1, 1] - org[1]))
        out["block_xy_to_base"] = float(np.hypot(tgt[0] - org[0], tgt[1] - org[1]))
        out["block_dz"] = float(tgt[2] - org[2])
        # geometric verdict, independent of the event-driven rubric
        out["geometric_on_top"] = bool(
            abs(tgt[0] - org[0]) < 0.021 and abs(tgt[1] - org[1]) < 0.021
            and abs(tgt[2] - (org[2] + 2 * BLOCK_SIZE)) < 0.013)
    else:
        out["block_moved"] = None
        out["min_xy_to_target"] = None
        out["geometric_on_top"] = None
    out["ee_z_min"] = float(ee[:, 2].min())
    out["ee_z_max"] = float(ee[:, 2].max())
    out["reached_height"] = bool(ee[:, 2].min() < BLOCK_Z + 0.02)
    out["entered_attach_radius"] = bool(
        out["min_xy_to_target"] is not None and out["min_xy_to_target"] < APPROACH_RADIUS)
    out["entered_reach_radius"] = bool(
        out["min_xy_to_target"] is not None and out["min_xy_to_target"] < REACH_RADIUS)

    if out["success"]:
        out["category"] = "success"
    elif out["geometric_on_top"]:
        out["category"] = "stacked_but_not_credited"
    elif out["grasped"] and not out["placed"]:
        out["category"] = "grasped_but_no_placement"
    elif out["entered_attach_radius"]:
        out["category"] = "in_position_no_grasp"
    elif out["entered_reach_radius"]:
        out["category"] = "near_miss"
    else:
        out["category"] = "never_approached"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="outputs/eval")
    ap.add_argument("--data", default="data/datasets/v2/episodes")
    ap.add_argument("--out", default="analysis/attribution.json")
    ap.add_argument("--md", default="analysis/attribution.md")
    args = ap.parse_args()

    ref = expert_reference(args.data)
    runs = []
    for p in sorted(glob.glob(str(Path(args.eval) / "*" / "episodes.json"))):
        d = json.loads(Path(p).read_text())
        per = d.get("per_episode") or []
        if not per or "ee_path" not in per[0]:
            continue
        eps = [analyse_episode(r) for r in per]
        cats: dict[str, int] = {}
        for e in eps:
            cats[e["category"]] = cats.get(e["category"], 0) + 1
        mxy = [e["min_xy_to_target"] for e in eps
               if e["min_xy_to_target"] is not None and e.get("block_moved") is False]
        runs.append({
            "run": Path(p).parent.name,
            "checkpoint": d.get("ckpt"),
            "seed0": d.get("seed0"),
            "episodes": len(eps),
            "success_rate": d.get("success_rate"),
            "mean_score": d.get("mean_score"),
            "grasp_rate": d.get("grasp_stage_success"),
            "place_rate": d.get("place_stage_success"),
            "n_static": len(mxy),
            "min_xy_median": float(np.median(mxy)) if mxy else None,
            "min_xy_p90": float(np.percentile(mxy, 90)) if mxy else None,
            "reach_rate_3cm": float(np.mean([e["entered_attach_radius"] for e in eps])),
            "reach_rate_5cm": float(np.mean([e["entered_reach_radius"] for e in eps])),
            "ee_z_min_median": float(np.median([e["ee_z_min"] for e in eps])),
            "categories": cats,
            "per_episode": eps,
        })

    blob = {"expert_reference": {k: v for k, v in ref.items() if k != "raw"}, "runs": runs}
    Path(args.out).write_text(json.dumps(blob, indent=2))

    lines = [
        "# Failure attribution: policy vs scripted expert",
        "",
        "Reference point is the centre of the yellow block (the grasp target). "
        f"Attach radius = {APPROACH_RADIUS * 100:.0f} cm (the simulator only attaches a block inside it).",
        "",
        "## Scripted expert (data/datasets/v2)",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| episodes | {ref['n']} |",
        f"| min EE->yellow xy distance, median | {ref['min_xy_median'] * 1000:.1f} mm |",
        f"| min EE->yellow xy distance, p95 | {ref['min_xy_p95'] * 1000:.1f} mm |",
        f"| min EE->yellow 3-D distance, median | {ref['min_3d_median'] * 1000:.1f} mm |",
        f"| lowest EE z, median | {ref['z_min_median']:.3f} m |",
        f"| episodes entering 3 cm | {ref['reach_rate'] * 100:.0f} % |",
        f"| control steps to enter 3 cm, median | {ref['t_reach_median']:.0f} / 150 |",
        "",
        "## Evaluated policies",
        "",
        "| run | eps | success | grasp | place | median min-dist | p90 | <=3 cm | <=5 cm | lowest EE z |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in runs:
        med = f"{r['min_xy_median'] * 1000:.0f} mm" if r["min_xy_median"] is not None else "-"
        p90 = f"{r['min_xy_p90'] * 1000:.0f} mm" if r["min_xy_p90"] is not None else "-"
        lines.append(
            f"| {r['run']} | {r['episodes']} | {r['success_rate']:.0%} | {r['grasp_rate']:.0%} | "
            f"{r['place_rate']:.0%} | {med} | {p90} | {r['reach_rate_3cm']:.0%} | "
            f"{r['reach_rate_5cm']:.0%} | {r['ee_z_min_median']:.3f} m |")
    lines += [
        "",
        "Distance columns use only episodes whose yellow block was never moved "
        "(the final pose then equals the initial one, so the distance is exact); "
        "the per-run counts are in parentheses: "
        + ", ".join(f"{r['run']} {r['n_static']}/{r['episodes']}" for r in runs) + ".",
    ]
    lines += ["", "## Failure categories", "", "| run | " +
              " | ".join(["never_approached", "near_miss", "in_position_no_grasp",
                          "grasped_but_no_placement", "stacked_but_not_credited", "success"]) + " |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in runs:
        cells = [str(r["categories"].get(k, 0)) for k in
                 ["never_approached", "near_miss", "in_position_no_grasp",
                  "grasped_but_no_placement", "stacked_but_not_credited", "success"]]
        lines.append(f"| {r['run']} | " + " | ".join(cells) + " |")
    Path(args.md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
