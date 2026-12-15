#!/usr/bin/env bash
# One-time environment preparation for fine-tuning lerobot/pi0_base on a GPU box.
#
# What it does (all steps are documented in docs/NOTES_DEBUG.md §15):
#   1. lerobot 0.4.4 + the patched transformers branch that π0 requires
#      (`fix/lerobot_openpi`; stock transformers >= 4.46 breaks lerobot's pi0 code).
#   2. download lerobot/pi0_base (~14 GB fp32) into $CKPT/pi0_base.
#   3. build $CKPT/pi0_base_local = symlink to the weights + a policy_preprocessor.json
#      that points at a locally available PaliGemma/Gemma tokenizer (google/paligemma-3b-pt-224
#      is gated) and drops the two processor steps lerobot 0.4.4 does not register.
#   4. convert the HDF5 dataset to LeRobot v3 format (needs av / torchcodec).
#
# Usage:  bash scripts/setup_pi0_env.sh            (run on the GPU machine, repo root)
set -euo pipefail

export USE_TF=0                      # transformers 4.53 imports tensorflow if present; the
                                     # preinstalled TF build is ABI-incompatible with numpy 2
CKPT="${CKPT:-$HOME/ckpt}"
HF_BASE="${HF_BASE:-https://huggingface.co}"

echo "[1/4] python deps"
pip3 install -q "lerobot==0.4.4" peft accelerate av
pip3 install -q "git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi"
pip3 install -q "huggingface_hub==0.36.2"
pip3 uninstall -y -q kernels || true   # kernels>=0.19 needs hf_hub>=1.32, transformers 4.53 needs <1.0

echo "[2/4] lerobot/pi0_base weights"
mkdir -p "$CKPT"
if [ ! -f "$CKPT/pi0_base/model.safetensors" ]; then
  python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('lerobot/pi0_base', local_dir='$CKPT/pi0_base')
"
fi

echo "[3/4] local policy dir with ungated tokenizer + trimmed processor pipelines"
mkdir -p "$CKPT/paligemma_tokenizer" "$CKPT/pi0_base_local"
for f in tokenizer.json tokenizer.model tokenizer_config.json special_tokens_map.json; do
  [ -f "$CKPT/paligemma_tokenizer/$f" ] || \
    curl -sL -o "$CKPT/paligemma_tokenizer/$f" "https://huggingface.co/unsloth/gemma-2-2b/resolve/main/$f"
done
cp -f "$CKPT/pi0_base/config.json" "$CKPT/pi0_base_local/" 2>/dev/null || true
ln -sf "$CKPT/pi0_base/model.safetensors" "$CKPT/pi0_base_local/model.safetensors"
python3 - <<EOF
import json, pathlib
src, dst = pathlib.Path("$CKPT/pi0_base"), pathlib.Path("$CKPT/pi0_base_local")
tok = "$CKPT/paligemma_tokenizer"
drop = {"relative_actions_processor", "absolute_actions_processor"}  # not in lerobot 0.4.4 registry
for name in ["policy_preprocessor.json", "policy_postprocessor.json"]:
    s = (src / name).read_text().replace("google/paligemma-3b-pt-224", tok)
    j = json.loads(s)
    j["steps"] = [st for st in j["steps"] if st.get("registry_name") not in drop]
    (dst / name).write_text(json.dumps(j, indent=2))
print("wrote", dst)
EOF

echo "[4/4] HDF5 -> LeRobot v3 dataset (skipped if already converted)"
if [ ! -f data/lerobot/stack_color_blocks_v2/meta/info.json ]; then
  USE_TF=0 python3 data/to_lerobot.py --src data/datasets/v2 --out data/lerobot/stack_color_blocks_v2
fi
echo "done.  next: bash scripts/train_pi0.sh"
