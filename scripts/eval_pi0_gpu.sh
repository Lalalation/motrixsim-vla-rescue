#!/usr/bin/env bash
# Evaluate a π0 PEFT/LoRA checkpoint with the same rubric + seeds as the MiniVLA runs.
# Run from the repo root on the GPU machine (rendering through Mesa lavapipe/Vulkan,
# policy on CUDA):
#   bash scripts/eval_pi0_gpu.sh outputs/pi0_lora_r32/checkpoints/002000/pretrained_model outputs/eval_pi0/step2000 20
set -euo pipefail

ADAPTER="${1:?usage: eval_pi0_gpu.sh <adapter_dir> <out_dir> [episodes]}"
OUT_DIR="${2:?}"
EPISODES="${3:-20}"

export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export VK_ICD_FILENAMES="$HOME/lvp_custom.json"
export WGPU_BACKEND=vulkan
export USE_TF=0
export PATH="$HOME/bin:$PATH"
export PYTHONPATH="$PWD"

xvfb-run -a python3 eval/run_eval.py \
  --pi0 "$ADAPTER" \
  --pi0-base "$HOME/ckpt/pi0_base_local" \
  --pi0-tokenizer "$HOME/ckpt/paligemma_tokenizer" \
  --pi0-stats data/lerobot/stack_color_blocks_v2/meta/stats.json \
  --device cuda \
  --episodes "$EPISODES" --seed0 5000 --replan 8 \
  --out "$OUT_DIR" --video
