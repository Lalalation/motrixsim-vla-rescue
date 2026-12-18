#!/usr/bin/env bash
# 微调 SmolVLA（lerobot 0.4.x）。需要装有 lerobot 的 Python 环境与一张 GPU。
#
# 数据来自 `python -m data.to_lerobot`（HDF5 → LeRobot 数据集）。
# 视觉编码器冻结、只训练 action expert，bf16 峰值显存约 12 GB。
#
#   STEPS=8000 BATCH=16 bash scripts/train_smolvla.sh
#   DATA_ROOT=data/lerobot/v3_256 OUT=outputs/smolvla_256 bash scripts/train_smolvla.sh
#
# 环境变量：
#   STEPS BATCH LR OUT DATA_ROOT REPO_ID SEED SAVE_FREQ
#   LERO_BIN   lerobot-train 可执行文件（默认从 PATH 找）
#   PY        用来解析默认路径的 python（默认 python）
set -euo pipefail
cd "$(dirname "$0")/.."

STEPS=${STEPS:-8000}
BATCH=${BATCH:-16}
LR=${LR:-1e-4}
OUT=${OUT:-outputs/smolvla}
DATA_ROOT=${DATA_ROOT:-data/lerobot/stack_color_blocks_v2}
REPO_ID=${REPO_ID:-local/$(basename "$DATA_ROOT")}
SEED=${SEED:-1000}
SAVE_FREQ=${SAVE_FREQ:-2000}
# 我们的数据集用 front/wrist 命名，smolvla_base 期望 camera1/2/3（第三路由 empty_cameras 补空）
RENAME_MAP=${RENAME_MAP:-'{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'}
BASE=${BASE:-ckpt/smolvla_base}
LERO_BIN=${LERO_BIN:-$("${PY:-python}" -c "import shutil,sys; p=shutil.which('lerobot-train'); sys.stdout.write(p or '')")}

if [[ -z "$LERO_BIN" ]]; then
  echo "找不到 lerobot-train：请先 pip install lerobot==0.4.4，或用 LERO_BIN=... 指定" >&2
  exit 1
fi
if [[ ! -d "$DATA_ROOT" ]]; then
  echo "数据集不存在：$DATA_ROOT（先跑 bash scripts/run_all.sh --stage convert）" >&2
  exit 1
fi

export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false

echo "[train_smolvla] data=$DATA_ROOT steps=$STEPS batch=$BATCH lr=$LR out=$OUT"

# lerobot 0.4.4 的 parser 在检测到 --policy.path 时会把所有 --policy.* 参数过滤掉，
# 因此基座权重这条路只传 path，其余 policy 超参必须写在基座的 config.json 里
# （device / dtype / train_expert_only / freeze_vision_encoder / optimizer_lr）。
if [[ -n "${BASE:-}" && -d "${BASE:-}" ]]; then
  POLICY_ARGS=(--policy.path="$BASE")
else
  POLICY_ARGS=(--policy.type=smolvla
               --policy.device=cuda
               --policy.use_amp=true
               --policy.train_expert_only=true
               --policy.freeze_vision_encoder=true
               --policy.optimizer_lr="$LR")
fi

"$LERO_BIN" \
  "${POLICY_ARGS[@]}" \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$DATA_ROOT" \
  --rename_map="$RENAME_MAP" \
  --dataset.video_backend=pyav \
  --batch_size="$BATCH" \
  --steps="$STEPS" \
  --save_freq="$SAVE_FREQ" \
  --log_freq=50 \
  --num_workers=4 \
  --output_dir="$OUT" \
  --wandb.enable=false \
  --eval_freq=0 \
  --seed="$SEED"
