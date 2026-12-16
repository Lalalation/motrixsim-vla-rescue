# 4090 一键重训 Runbook（SmolVLA + 归一化修正）

目标：在 GPU 机上用 **v2（139 集 @128）+ `--std-floor 0.05`** 重训 SmolVLA，验证「修完归一化病态能否稳定出正分」。
训练只用到 `lerobot` 与数据，**不需要** MotrixSim / Vulkan（渲染与评测都在 CPU 机）。

时间预算：环境 10 min + 数据 2 min + 训练 45–60 min（RTX 4090，bf16，峰值显存约 12.3 GB）。

---

## 1. 环境

```bash
git clone https://<TOKEN>@github.com/Lalalation/motrixsim-vla-rescue.git
cd motrixsim-vla-rescue

python3.11 -m venv ~/venv-smolvla && source ~/venv-smolvla/bin/activate
pip install --upgrade pip
pip install "lerobot==0.4.4"

# 确认是 CUDA 版 torch；如果是 CPU 版，重装：
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

`requirements.txt` 里的 `motrixsim` 只有 Linux x86_64 + cp311 的 wheel，且训练用不到，**GPU 机上不要装**。

## 2. 数据（二选一）

**(a) 直接下载已转换好的 LeRobot 数据集**（推荐，约 80 MB）

```bash
curl -L -H "Authorization: token $TOKEN" \
  -o lerobot_v2_stdfloor.tgz \
  https://github.com/Lalalation/motrixsim-vla-rescue/releases/download/v0.6-lerobot-v2-stdfloor/lerobot_v2_stdfloor.tgz
tar xzf lerobot_v2_stdfloor.tgz          # 解出 data/lerobot/stack_color_blocks_v2/
```

**(b) 从 HDF5 现场转换**

```bash
# 需要 release 里的 07_datasets_v2.tgz（259 MB，HDF5 原始数据）
tar xzf 07_datasets_v2.tgz               # 解出 data/datasets/v2/
python -m data.to_lerobot --src data/datasets/v2 \
  --out data/lerobot/stack_color_blocks_v2 --std-floor 0.05 --overwrite
```

**校验归一化修正已生效**（两个最小值都应约等于 0.05，而不是 1e-4）：

```bash
python - <<'PY'
import json
s = json.load(open("data/lerobot/stack_color_blocks_v2/meta/stats.json"))
print("action std min      :", round(min(s["action"]["std"]), 4))
print("observation std min :", round(min(s["observation.state"]["std"]), 4))
print("episodes/frames:", json.load(open("data/lerobot/stack_color_blocks_v2/meta/info.json"))["total_episodes"])
PY
```

## 3. base 权重

```bash
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download lerobot/smolvla_base --local-dir ckpt/smolvla_base
```

（也可以不下载，直接把 `BASE=lerobot/smolvla_base` 交给训练脚本，让它自己拉。）

## 4. 训练（一条命令）

```bash
mkdir -p outputs/logs
BASE=ckpt/smolvla_base \
DATA_ROOT=data/lerobot/stack_color_blocks_v2 \
STEPS=8000 BATCH=16 LR=1e-4 \
OUT=outputs/smolvla_v3_stdfloor \
PY=$(which python) \
bash scripts/train_smolvla.sh 2>&1 | tee outputs/logs/train_smolvla_stdfloor.log
```

- 冻结视觉编码器、只训 action expert（约 100 M / 450 M）
- 显存不足就把 `BATCH=8`
- 每 2000 步存一次：`outputs/smolvla_v3_stdfloor/checkpoints/{002000,004000,006000,008000}/`

## 5. 产物回传

```bash
tar czf smolvla_v3_stdfloor.tgz -C outputs/smolvla_v3_stdfloor checkpoints
md5sum smolvla_v3_stdfloor.tgz
```

传回 CPU 机的方式任选：`scp`、上传 Release、或者直接放到共享盘。
评测只需要 `checkpoints/008000/pretrained_model/`（`config.json` + `model.safetensors`）。

## 6. 在 CPU 机评测（渲染只在这里可用）

```bash
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json WGPU_BACKEND=vulkan

bash scripts/run_all.sh --stage eval --backend smolvla \
  --ckpt /path/to/checkpoints/008000/pretrained_model \
  --dataset data/datasets/v2 \
  --lerobot-dir data/lerobot/stack_color_blocks_v2 \
  --eval-eps 20 --seed0 5000 --img-size 128
```

产出：`outputs/eval/smolvla/summary.json`（SR / 平均分 / 分阶段成功率 / 平均时长）+ 每回合成功/失败视频。

## 7. 结果判读

| 观察 | 结论与下一步 |
| --- | --- |
| SR > 0，且抓取率明显上升 | 归一化病态是主因，修正有效 → 重录 Demo，再补 π0 |
| 抓取率仍为 0 | 归一化不是唯一原因 → 按 `docs/REPORT.md` §6.5 下一档：去掉 7 维关节速度 / 改 MIN_MAX 归一化 |
| 有抓取但叠不上 | 转为放置精度问题 → 加数据（139 → 300 集）或加大 replan 频率 |

## 8. 常见问题

| 现象 | 处理 |
| --- | --- |
| `torch.cuda.is_available() == False` | 装 cu121 版 torch（见 §1） |
| 找不到 `lerobot-train` | `pip show lerobot` 确认装在当前 venv；或用 `LERO_BIN=$(which lerobot-train)` |
| OOM | `BATCH=8`，或 `--policy.dtype=bfloat16` 已默认 |
| 下载 base 权重很慢 | `export HF_ENDPOINT=https://hf-mirror.com` |
| 想同时试 256 分辨率 | 需先全量重采 139 集 @256（约 2.2 h CPU），再用 `--img-size 256` 转换与评测 |

## 9. 256 分辨率消融（进阶 7 / 分辨率验证）

139 集 @256 数据已采完并转好（`--std-floor 0.05`，139 集 / 11,881 帧，打包 27,061,710 B，
md5 `39a45c97ab0a2c7b968ce6b0a0eb994f`）。

```bash
# 数据：Release 资产（若尚未上传，用仓库内 deliverables/datasets/lerobot_v3_256.tgz）
curl -L -o lerobot_v3_256.tgz \
  https://github.com/Lalalation/motrixsim-vla-rescue/releases/download/v0.7-lerobot-v3-256/lerobot_v3_256.tgz
tar xzf lerobot_v3_256.tgz          # 解出 data/lerobot/v3_256/

# 训练：与 128 完全同配置，只换数据
BASE=ckpt/smolvla_base DATA_ROOT=data/lerobot/v3_256 STEPS=8000 BATCH=16 \
OUT=outputs/smolvla_v3_256 PY=$(which python) bash scripts/train_smolvla.sh

# 评测：分辨率必须与数据一致
bash scripts/run_all.sh --stage eval --backend smolvla \
  --ckpt /path/to/checkpoints/008000/pretrained_model \
  --dataset data/datasets/v3_256 --lerobot-dir data/lerobot/v3_256 \
  --eval-eps 20 --seed0 5000 --img-size 256
```

只改分辨率、其它全不变，才能把“128 下 0 分”归因到观测信息量而不是别的因素。
