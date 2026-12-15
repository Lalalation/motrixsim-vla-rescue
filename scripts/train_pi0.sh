#!/usr/bin/env bash
# π0 LoRA post-training on the synthetic stack_color_blocks_v2 dataset.
# Uses the official LeRobot training entry point (lerobot_train.py) with PEFT.
#   bash scripts/train_pi0.sh                 # full run (2000 steps, ~75 min on a 4090)
#   STEPS=100 bash scripts/train_pi0.sh       # smoke test
set -euo pipefail

export USE_TF=0
CKPT="${CKPT:-$HOME/ckpt}"
OUT="${OUT:-outputs/pi0_lora_r32}"
STEPS="${STEPS:-2000}"
BATCH="${BATCH:-16}"
LORA_R="${LORA_R:-32}"

TRAIN_PY="$(python3 -c 'import lerobot, pathlib; print(pathlib.Path(lerobot.__file__).parent / "scripts" / "lerobot_train.py")')"

python3 "$TRAIN_PY" \
  --policy.path="$CKPT/pi0_base_local" \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=1e-4 \
  --policy.scheduler_warmup_steps=100 \
  --policy.scheduler_decay_steps="$STEPS" \
  --policy.scheduler_decay_lr=1e-5 \
  --policy.device=cuda \
  --peft.method_type=LORA --peft.r="$LORA_R" \
  --dataset.repo_id=local/stack_color_blocks_v2 \
  --dataset.root="$PWD/data/lerobot/stack_color_blocks_v2" \
  --dataset.video_backend=pyav \
  --rename_map='{"observation.images.front": "observation.images.base_0_rgb", "observation.images.wrist": "observation.images.left_wrist_0_rgb"}' \
  --batch_size="$BATCH" --steps="$STEPS" --log_freq=25 --save_freq=500 --save_checkpoint=true \
  --num_workers=4 --output_dir="$OUT" --wandb.enable=false --eval_freq=0 --seed=1000
