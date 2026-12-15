#!/usr/bin/env bash
# Score a SmolVLA checkpoint with the official rubric: 20 episodes, the same
# seed0 / replan / rubric as every other policy, one success-or-failure video per
# episode (required by the task).
#
# CPU box only: MotrixSim renders correctly here and nowhere else, so the
# rollouts stay here even though the checkpoint was trained on the 4090.
#
#   bash scripts/eval_smolvla.sh                      # 20 episodes -> outputs/eval/smolvla
#   CKPT=/opt/ckpt/smolvla_base bash scripts/eval_smolvla.sh   # zero-shot baseline
#   SEED0=5100 OUT=outputs/eval/smolvla_seed2 bash scripts/eval_smolvla.sh  # second seed block
#
# CKPT must be a directory with config.json + model.safetensors, i.e. either the
# released lerobot/smolvla_base or the `pretrained_model` subdir of a
# lerobot-train checkpoint (checkpoints/008000/pretrained_model).
set -euo pipefail
cd "$(dirname "$0")/.."
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json WGPU_BACKEND=vulkan HF_HUB_OFFLINE=1

CKPT=${CKPT:-/opt/ckpt/smolvla_v2}
DATA=${DATA:-data/lerobot/stack_color_blocks_v2}
OUT=${OUT:-outputs/eval/smolvla}
EPISODES=${EPISODES:-20}
SEED0=${SEED0:-5000}
REPLAN=${REPLAN:-8}
THREADS=${THREADS:-4}

mkdir -p "$OUT"
echo "[eval] ckpt=$CKPT seeds=$SEED0..$((SEED0 + EPISODES - 1)) out=$OUT"
/opt/venv-smolvla/bin/python -m eval.run_eval \
  --smolvla "$CKPT" --smolvla-data "$DATA" \
  --device cpu --episodes "$EPISODES" --seed0 "$SEED0" \
  --replan "$REPLAN" --threads "$THREADS" \
  --video --out "$OUT"