#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 一键复现：环境自检 → 合成数据采集 → 质检 → LeRobot 转换 → 训练 → 评测 → 报告
#
# 所有路径都由参数/环境变量给出，没有硬编码的家目录。
#
#   bash scripts/run_all.sh                    # 全流程（默认 MiniVLA 后端）
#   bash scripts/run_all.sh --quick            # 冒烟版：8 集 / 300 步 / 4 回合
#   bash scripts/run_all.sh --stage collect    # 只采数据
#   bash scripts/run_all.sh --stage train --backend smolvla --device cuda
#   bash scripts/run_all.sh --stage eval --ckpt outputs/runs/minivla/ckpt_best.pt
#
# 可用参数见 `--help`。环境变量 PY / PY_SMOLVLA 可指定两个不同的解释器
# （渲染/评测环境与 lerobot 训练环境往往是分开的）。
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."

# ---------------------------------------------------------------- 默认值
STAGE=all                 # check | collect | qc | convert | train | eval | report | all
BACKEND=minivla           # minivla | smolvla | none
DATASET=data/datasets/v2
IMG_SIZE=128
COLLECT_EPS=140
TRAIN_STEPS=6000
TRAIN_BATCH=48
EVAL_EPS=20
SEED0=5000
REPLAN=8
DEVICE=auto               # auto | cpu | cuda
CKPT=
OUT_EVAL=
QUICK=0
DOMAIN_RAND=0
OVERWRITE=0
LEROBOT_DIR=

PY=${PY:-}
PY_SMOLVLA=${PY_SMOLVLA:-}

# 解释器自动探测：优先显式 PY，其次 python / python3，最后 .venv
if [[ -z "$PY" ]]; then
  if command -v python >/dev/null 2>&1; then PY=python
  elif command -v python3 >/dev/null 2>&1; then PY=python3
  elif [[ -x .venv/bin/python ]]; then PY=.venv/bin/python
  else echo "找不到 python 解释器，请用 PY=/path/to/python 指定" >&2; exit 1
  fi
fi
PY_SMOLVLA=${PY_SMOLVLA:-$PY}

usage() {
  cat <<'EOF'
一键复现：环境自检 → 合成数据采集 → 质检 → LeRobot 转换 → 训练 → 评测 → 报告

  bash scripts/run_all.sh                    # 全流程（默认 MiniVLA 后端）
  bash scripts/run_all.sh --quick            # 冒烟版：8 集 / 300 步 / 4 回合
  bash scripts/run_all.sh --stage collect    # 只采数据
  bash scripts/run_all.sh --stage train --backend smolvla --device cuda
  bash scripts/run_all.sh --stage eval --ckpt outputs/runs/minivla/ckpt_best.pt

环境变量：PY（渲染/评测解释器）、PY_SMOLVLA（lerobot 解释器）、EVAL_DEVICE（评测设备）。

参数：
  --stage S        执行阶段：check|collect|qc|convert|train|eval|report|all（默认 all）
  --backend B      训练后端：minivla|smolvla|none（默认 minivla）
  --dataset D      数据集目录（默认 data/datasets/v2）
  --lerobot-dir D  转换后的 LeRobot 数据集目录（默认 data/lerobot/<dataset 名>）
  --img-size N     相机分辨率（默认 128）
  --collect-eps N  采集回合数（默认 140）
  --train-steps N  训练步数（默认 6000）
  --train-batch N  批大小（默认 48）
  --eval-eps N     评测回合数（默认 20）
  --seed0 N        评测首个种子（默认 5000）
  --replan N       chunk 重规划间隔（默认 8）
  --device D       auto|cpu|cuda（默认 auto）
  --ckpt P         训练产物路径（评测用；smolvla 为 pretrained_model 目录）
  --out-eval D     评测输出目录（默认 outputs/eval/<backend>）
  --domain-rand    采集时开启域随机化
  --overwrite      覆盖已有数据/转换结果
  --quick          冒烟参数（8 集 / 300 步 / 4 回合）
  -h, --help       本帮助
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE=$2; shift 2 ;;
    --backend) BACKEND=$2; shift 2 ;;
    --dataset) DATASET=$2; shift 2 ;;
    --lerobot-dir) LEROBOT_DIR=$2; shift 2 ;;
    --img-size) IMG_SIZE=$2; shift 2 ;;
    --collect-eps) COLLECT_EPS=$2; shift 2 ;;
    --train-steps) TRAIN_STEPS=$2; shift 2 ;;
    --train-batch) TRAIN_BATCH=$2; shift 2 ;;
    --eval-eps) EVAL_EPS=$2; shift 2 ;;
    --seed0) SEED0=$2; shift 2 ;;
    --replan) REPLAN=$2; shift 2 ;;
    --device) DEVICE=$2; shift 2 ;;
    --ckpt) CKPT=$2; shift 2 ;;
    --out-eval) OUT_EVAL=$2; shift 2 ;;
    --domain-rand) DOMAIN_RAND=1; shift ;;
    --overwrite) OVERWRITE=1; shift ;;
    --quick) QUICK=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "未知参数: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ $QUICK -eq 1 ]]; then
  COLLECT_EPS=8; TRAIN_STEPS=300; EVAL_EPS=4; TRAIN_BATCH=16
fi

# 软件渲染（无 GPU 的 Linux 机器）；已有设置则不覆盖
export VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/lvp_icd.json}
export WGPU_BACKEND=${WGPU_BACKEND:-vulkan}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false

OUT_EVAL=${OUT_EVAL:-outputs/eval/$BACKEND}
LEROBOT_DIR=${LEROBOT_DIR:-data/lerobot/$(basename "$DATASET")}
LOG_DIR=outputs/logs
mkdir -p "$LOG_DIR" "$OUT_EVAL"

log() { printf '\n\033[1m[run_all] %s\033[0m\n' "$*"; }

# ---------------------------------------------------------------- 各阶段
do_check() {
  log "环境自检：相机 / IK / 脚本抓放"
  "$PY" scripts/check_render.py
}

do_collect() {
  log "合成数据采集 → $DATASET（$COLLECT_EPS 集，${IMG_SIZE}px）"
  local extra=()
  [[ $DOMAIN_RAND -eq 1 ]] && extra+=(--domain-rand)
  [[ $OVERWRITE -eq 1 ]] && extra+=(--overwrite)
  "$PY" -m data.collect --episodes "$COLLECT_EPS" --out "$DATASET" \
      --img-size "$IMG_SIZE" "${extra[@]}"
}

do_qc() {
  log "数据质检"
  "$PY" -m data.qc --src "$DATASET" --out "$DATASET/qc_report.json"
}

do_convert() {
  log "转换 LeRobot 数据集 → $LEROBOT_DIR"
  local extra=()
  [[ $OVERWRITE -eq 1 ]] && extra+=(--overwrite)
  "$PY_SMOLVLA" -m data.to_lerobot --src "$DATASET" --out "$LEROBOT_DIR" \
      --repo-id "local/$(basename "$DATASET")" "${extra[@]}"
}

do_train() {
  case "$BACKEND" in
    minivla)
      CKPT=${CKPT:-outputs/runs/minivla/ckpt_best.pt}
      log "训练 MiniVLA → $CKPT"
      "$PY" train.py --data "$DATASET" --model minivla \
          --steps "$TRAIN_STEPS" --batch "$TRAIN_BATCH" \
          --device "$DEVICE" --out outputs/runs/minivla \
          | tee "$LOG_DIR/train_minivla.log"
      ;;
    smolvla)
      CKPT=${CKPT:-outputs/smolvla/checkpoints/last/pretrained_model}
      log "微调 SmolVLA（需 lerobot 环境，GPU）→ outputs/smolvla"
      STEPS="$TRAIN_STEPS" BATCH="$TRAIN_BATCH" DATA_ROOT="$LEROBOT_DIR" \
      OUT=outputs/smolvla bash scripts/train_smolvla.sh \
          | tee "$LOG_DIR/train_smolvla.log"
      ;;
    none) log "跳过训练（--backend none）" ;;
    *) echo "未知后端: $BACKEND" >&2; exit 2 ;;
  esac
}

do_eval() {
  log "评测：$EVAL_EPS 回合，种子 $SEED0..$((SEED0 + EVAL_EPS - 1))，replan=$REPLAN → $OUT_EVAL"
  local common=(--episodes "$EVAL_EPS" --seed0 "$SEED0" --replan "$REPLAN"
                --img-size "$IMG_SIZE" --video --out "$OUT_EVAL")
  case "$BACKEND" in
    smolvla)
      # 评测默认在 CPU 上跑：GPU 机上 MotrixSim 渲染不可用（无 CUDA 上下文）
      "$PY" -m eval.run_eval --smolvla "$CKPT" --smolvla-data "$LEROBOT_DIR" \
            --device "${EVAL_DEVICE:-cpu}" "${common[@]}"
      ;;
    minivla)
      "$PY" -m eval.run_eval --ckpt "$CKPT" "${common[@]}"
      ;;
    *) echo "评测需要 --backend minivla|smolvla" >&2; exit 2 ;;
  esac
}

do_report() {
  log "生成报告：官方口径重算 + 失败归因 + 评分口径审计"
  "$PY" -m analysis.rescore_official || echo "警告：官方口径重算失败（可否没有评测记录？）"
  "$PY" -m analysis.failure_attribution || echo "警告：失败归因失败"
  "$PY" -m analysis.rubric_audit || echo "警告：评分口径审计失败"
  "$PY" -m analysis.norm_audit \
      --meta "${LEROBOT_DIR}/meta/stats.json" || echo "警告：归一化体检失败（还没转换数据集？）"
}

run_stage() {
  case "$1" in
    check) do_check ;;
    collect) do_collect ;;
    qc) do_qc ;;
    convert) do_convert ;;
    train) do_train ;;
    eval) do_eval ;;
    report) do_report ;;
    *) echo "未知阶段: $1" >&2; exit 2 ;;
  esac
}

if [[ "$STAGE" == "all" ]]; then
  do_check
  do_collect
  do_qc
  do_convert
  do_train
  do_eval
  do_report
else
  run_stage "$STAGE"
fi

log "完成。评测结果：$OUT_EVAL/summary.json"
