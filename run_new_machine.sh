#!/usr/bin/env bash
# 在新沙箱上从零重建，并跑第二组种子（5100–5119）的 20 回合评测，结果自动回传 GitHub。
#
# 用法（把 <TOKEN> 换成 PAT）：
#   curl -fsSL -H "Authorization: Bearer <TOKEN>" \
#     https://api.github.com/repos/Lalalation/motrixsim-vla-rescue/contents/run_new_machine.sh \
#     -H "Accept: application/vnd.github.raw" -o /tmp/boot.sh && bash /tmp/boot.sh <TOKEN>
#
# 全部过程写进 /workspace/bootstrap.log，断了也能 tail -f 看。
set -uo pipefail

TOKEN="${1:-}"
REPO=Lalalation/motrixsim-vla-rescue
API="https://api.github.com/repos/$REPO"
ROOT=/workspace/motrixsim-vla-stack
H="Authorization: Bearer $TOKEN"
LOG=/workspace/bootstrap.log

mkdir -p "$ROOT"
exec > >(tee -a "$LOG") 2>&1
log() { echo "[$(date +%H:%M:%S)] $*"; }

if [[ -z "$TOKEN" ]]; then log "缺少 TOKEN 参数"; exit 2; fi
cd "$ROOT"

log "1/8 系统依赖（mesa lavapipe + ffmpeg + venv）"
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  mesa-vulkan-drivers libvulkan1 vulkan-tools ffmpeg python3-venv unzip
log "  icd: $(ls /usr/share/vulkan/icd.d/ 2>/dev/null | tr '\n' ' ')"

log "2/8 代码包"
if [[ -f sim/env.py && -f eval/run_eval.py ]]; then
  log "  已存在，跳过"
else
  curl -fsSL -H "$H" -H "Accept: application/vnd.github.raw" \
    "$API/contents/11_code_docs_assets.tgz" -o /tmp/11.tgz || { log "代码包下载失败"; exit 1; }
  tar xzf /tmp/11.tgz -C "$ROOT" || { log "代码包解压失败"; exit 1; }
fi

log "3/8 SDK wheels + 数据集 + lerobot meta"
[[ -f /tmp/03.tar ]] || curl -fsSL -H "$H" -H "Accept: application/vnd.github.raw" \
  "$API/contents/03_sdk_wheels.tar" -o /tmp/03.tar
mkdir -p /tmp/wheels && tar xf /tmp/03.tar -C /tmp/wheels

if [[ ! -d data/datasets/v2 ]]; then
  [[ -f /tmp/07.tgz ]] || curl -fsSL -H "$H" -H "Accept: application/vnd.github.raw" \
    "$API/contents/07_datasets_v2.tgz" -o /tmp/07.tgz
  first=$(tar tzf /tmp/07.tgz | head -1)
  case "$first" in
    data/*) mkdir -p "$ROOT" && tar xzf /tmp/07.tgz -C "$ROOT" ;;
    *)      mkdir -p data && tar xzf /tmp/07.tgz -C data ;;
  esac
fi

if [[ ! -f data/lerobot/stack_color_blocks_v2/meta/info.json ]]; then
  [[ -f /tmp/02.tgz ]] || curl -fsSL -H "$H" -H "Accept: application/vnd.github.raw" \
    "$API/contents/02_results.tgz" -o /tmp/02.tgz
  tar xzf /tmp/02.tgz -C "$ROOT"
fi
if [[ ! -f data/lerobot/stack_color_blocks_v2/meta/info.json ]]; then
  log "  lerobot meta 缺失，无法评测"; exit 1
fi

log "4/8 8000 步权重"
if [[ ! -f /opt/ckpt/smolvla_v2_008000/config.json ]]; then
  aid=$(curl -fsS -H "$H" "$API/releases" | python3 -c "
import sys, json
for a in json.load(sys.stdin)[0]['assets']:
    if a['name'] == '09_smolvla_v2_008000.tar':
        print(a['id']); break
")
  [[ -n "${aid:-}" ]] || { log "  release 里找不到 09 权重"; exit 1; }
  curl -fsSL -H "$H" -H "Accept: application/octet-stream" \
    "$API/releases/assets/$aid" -o /tmp/09.tar
  mkdir -p /opt/ckpt/smolvla_v2_008000
  tar xf /tmp/09.tar -C /opt/ckpt/smolvla_v2_008000
  if [[ -d /opt/ckpt/smolvla_v2_008000/pretrained_model ]]; then
    mv /opt/ckpt/smolvla_v2_008000/pretrained_model/* /opt/ckpt/smolvla_v2_008000/
    rmdir /opt/ckpt/smolvla_v2_008000/pretrained_model
  fi
  rm -f /tmp/09.tar
fi

log "5/8 venv + 依赖（torch CPU / lerobot 0.4.4）"
if [[ ! -x /opt/venv/bin/python ]]; then
  python3 -m venv /opt/venv
  /opt/venv/bin/pip -q install --upgrade pip
fi
/opt/venv/bin/pip -q install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"
/opt/venv/bin/pip -q install "lerobot==0.4.4" h5py matplotlib pillow imageio imageio-ffmpeg av
/opt/venv/bin/pip -q install /tmp/wheels/*.whl 2>/dev/null || \
  /opt/venv/bin/pip -q install --force-reinstall /tmp/wheels/*.whl
/opt/venv/bin/python -c "import motrixsim, torch, lerobot; print('  ok', torch.__version__)"

log "6/8 渲染自检"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
export WGPU_BACKEND=vulkan
export PYTHONPATH="$ROOT"
/opt/venv/bin/python scripts/check_render.py || { log "  渲染自检失败，见上"; exit 1; }

log "7/8 评测 seed 5100–5119（20 回合 + 视频）"
OUT=outputs/eval/smolvla_seed5100
if [[ ! -f $OUT/summary.json ]]; then
  /opt/venv/bin/python -m eval.run_eval \
    --smolvla /opt/ckpt/smolvla_v2_008000 \
    --smolvla-data data/lerobot/stack_color_blocks_v2 \
    --episodes 20 --seed0 5100 --out $OUT --video --threads 16
fi
cat $OUT/summary.json 2>/dev/null

log "8/8 回传结果到 GitHub release v0.2-seed5100"
TAG=v0.2-seed5100
curl -fsS -X POST -H "$H" -H "Content-Type: application/json" \
  -d "{\"tag_name\":\"$TAG\",\"name\":\"seed 5100-5119 第二组评测\",\"body\":\"second seed group, 20 episodes\"}" \
  "$API/releases" -o /tmp/rel.json 2>/dev/null
UP=$(python3 -c "
import json
try:
    d = json.load(open('/tmp/rel.json'))
    print(d.get('upload_url', '').split('{')[0])
except Exception:
    print('')
")
[[ -n "$UP" ]] || UP=$(curl -fsS -H "$H" "$API/releases/tags/$TAG" | python3 -c "import sys,json;print(json.load(sys.stdin)['upload_url'].split('{')[0])")

tar czf /tmp/results_seed5100.tgz -C "$ROOT" outputs/eval/smolvla_seed5100 outputs/logs 2>/dev/null
curl -fsS -X POST -H "$H" -H "Content-Type: application/octet-stream" -H "Expect:" \
  -T /tmp/results_seed5100.tgz "$UP?name=results_seed5100.tgz" \
  -o /tmp/a.json -w "  upload http=%{http_code}\n"

log "全部完成。结果：$ROOT/$OUT"
