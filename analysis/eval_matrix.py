"""Evaluate one checkpoint under different visual conditions (domain-randomisation ablation)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/runs/minivla/ckpt_best.pt")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=9000)
    args = ap.parse_args()

    cases = [("clean", []), ("domain_rand", ["--domain-rand"])]
    rows = []
    for name, extra in cases:
        out = ROOT / "outputs" / "ablations" / f"dr_eval_{name}"
        cmd = [sys.executable, "-m", "eval.run_eval", "--ckpt", str(ROOT / args.ckpt),
               "--episodes", str(args.episodes), "--out", str(out),
               "--seed0", str(args.seed0), *extra]
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True,
                       env={"VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/lvp_icd.json",
                            "WGPU_BACKEND": "vulkan", "PYTHONPATH": str(ROOT),
                            "PATH": "/usr/local/bin:/usr/bin:/bin"})
        s = json.loads((out / "summary.json").read_text())
        rows.append({"case": name, **{k: s[k] for k in
                     ("success_rate", "mean_score", "grasp_stage_success", "place_stage_success")}})
    (ROOT / "outputs" / "ablations" / "dr_eval_matrix.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
