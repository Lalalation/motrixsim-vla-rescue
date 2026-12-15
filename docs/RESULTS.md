# 结果（Results）

> 本文件由 `python -m analysis.report` 自动生成，数字来自 `outputs/` 下的原始记录。

## 1. 总览：所有 20 回合评测

全部条目使用**同一个评测器**：随机初始位姿、种子 5000–5019、动作块重规划间隔 8 步、
同一 RoboChallenge rubric（抓取 2 分 / 叠放 8 分，共 10 分）。

| 模型 | 说明 | 参数量 | 训练数据 | 成功率 | 平均得分 | 抓取成功 | 抓对颜色 | 叠放成功 | 回合时长 | 回合数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| π0 (3.50B, LoRA r=32) | **开源基线**：PaliGemma-3B + 300M action expert，flow matching，chunk=50 | 3.50 B (可训 2.77 M) | v2 (LeRobot, 139 ep) | **0%** | 0.70 ± 1.51 | 20% | 10% | 0% | 15.0 s | 20 |
| MiniVLA-big + 位置编码 (4.83M) | 同 v2，语言编码改为正弦位置编码 + 2 层 Transformer，能区分词序 | 4.83 M | v2 (139 ep) | **5%** | 2.67 ± 2.48 | 70% | 40% | 5% | 14.7 s | 20 |
| MiniVLA-big + v2 数据 (4.83M) | 同 big70，数据扩到 139 ep / 11.8k 帧 | 4.83 M | v2 (139 ep) | **10%** | 2.52 ± 3.05 | 55% | 35% | 10% | 14.7 s | 20 |
| MiniVLA-big (4.83M) | 同架构加宽到 d=256/4 层、20k 步；70 ep | 4.83 M | v1 (70 ep) | **5%** | 2.33 ± 2.19 | 75% | 20% | 5% | 14.6 s | 20 |
| MiniVLA (2.03M) | CNN+语言+本体 → 条件 token → flow-matching 动作专家；词袋语言编码；70 ep | 2.03 M | v1 (70 ep) | **10%** | 2.38 ± 2.88 | 60% | 25% | 10% | 14.5 s | 20 |
| SmolVLA 8 000 步 (450M) | **开源基线微调**：SmolVLM2-500M + 100M action expert，冻结视觉只训 expert | 450 M (可训 ~100 M) | v2 (139 ep) | **0%** | 0.50 ± 1.50 | 10% | 10% | 0% | 15.0 s | 20 |
| SmolVLA 2 000 步 (450M) | 同上，早停 checkpoint（抓取更多但未学会颜色） | 450 M (可训 ~100 M) | v2 (139 ep) | **0%** | 0.38 ± 0.89 | 15% | 0% | 0% | 15.0 s | 20 |
| SmolVLA 零样本 | 未微调直接评测（对照） | 450 M | - | **0%** | 0.00 ± 0.00 | 0% | 0% | 0% | 15.0 s | 20 |

> `π0` 行：基座冻结，仅训练 2.77 M 的 LoRA adapter；其余行为本任务自研的 MiniVLA 系列（作为负对照/消融）。

## 2. 主实验：MiniVLA on 合成数据（v1, 70 ep, 6000 步）

| 项目 | 值 |
| --- | --- |
| 训练步数 | 6000 |
| 参数量 | 2.03 M |
| 动作块长度 H | 16 |
| 重规划间隔 | 8 步 |
| 训练集 / 验证集 | 5365 / 548 frames (63 / 7 episodes) |
| 最终 train loss | 0.0187 |
| 最佳 val loss | 0.1302 |

### 评测（RoboChallenge rubric，随机初始位姿）

| 指标 | 数值 |
| --- | --- |
| 回合数 | 20 |
| **成功率** | **10%** |
| 平均得分 (满分 10) | 2.38 ± 2.88 |
| 平均回合时长 | 14.5 s |
| 抓取阶段成功率 | 60% |
| 放置阶段成功率（抓取→叠放） | 10% |
| 平均重试次数 | 0.50 |

各阶段通过率：

| 阶段 | 通过率 |
| --- | --- |
| grasp | 60% |
| grasp_color | 25% |
| place | 10% |
| place_color | 10% |

![loss](figures/loss_curve.png)

## 3. 开源 VLA 基线：π0（`lerobot/pi0_base` + LoRA）

| 项目 | 值 |
| --- | --- |
| 基座 | `lerobot/pi0_base`（PaliGemma-3B + 300M action expert） |
| 微调方式 | PEFT LoRA r=32，基座冻结，目标模块为 π0 官方默认 |
| 可训练参数 / 总参数 | 2.77 M / 3.5 B |
| 训练数据 | `data/lerobot/stack_color_blocks_v2`（LeRobot v3，139 ep / 11847 帧） |
| 训练步数 / batch | 2000 步 / 16 |
| 优化器 | AdamW lr 0.0001，cosine 衰减 |
| 精度 / 显存 | bf16 + gradient checkpointing，峰值 12.3 GB（RTX 4090 24 GB） |
| 训练耗时 | 75 分钟（2.25 s/step） |
| loss | 0.657 → 0.186 |

![pi0 loss](figures/pi0_loss_curve.png)

| 指标 | 数值 |
| --- | --- |
| 回合数 | 20 |
| **成功率** | **0%** |
| 平均得分 (满分 10) | 0.70 ± 1.51 |
| 抓取阶段成功率 | 20% |
| 叠放阶段成功率 | 0% |
| 平均重试次数 | 0.10 |

> 2000→4000 续训在 step 2076 中止（远程 GPU 实例 SSH 失联，kex_exchange_identification）；评测使用 step 2000 的 adapter。

失败原因与调参空间见 [`docs/PI0_ANALYSIS.md`](PI0_ANALYSIS.md)。

## 4. 消融与基线对比（MiniVLA，8 回合/项）

### 不同模型 / 基线对比

| 实验 | 参数量 | 成功率 | 平均得分 | 抓取成功 | 放置成功 | 回合时长 | 回合数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BC-L1 (确定性头) | 2.03 M | 0% | 0.75 | 38% | 0% | 15.0 s | 8 |
| BC-仅本体 | 1.01 M | 0% | 0.31 | 12% | 0% | 15.0 s | 8 |
| MiniVLA (flow matching) | 2.03 M | 0% | 1.06 | 50% | 0% | 15.0 s | 8 |

### 数据量消融

| 实验 | 参数量 | 成功率 | 平均得分 | 抓取成功 | 放置成功 | 回合时长 | 回合数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 25% 数据 | 2.03 M | 0% | 1.31 | 50% | 0% | 15.0 s | 8 |

### 专家轨迹质量

| 实验 | 参数量 | 成功率 | 平均得分 | 抓取成功 | 放置成功 | 回合时长 | 回合数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 降质专家数据 (sigma=0.20) | 2.03 M | 0% | 1.25 | 38% | 0% | 15.0 s | 8 |

### 语言指令是否被使用

| 实验 | 参数量 | 成功率 | 平均得分 | 抓取成功 | 放置成功 | 回合时长 | 回合数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 打乱语言指令 | 2.03 M | 0% | 1.12 | 62% | 0% | 15.0 s | 8 |

## 5. 复现说明

小模型与消融（CPU 即可）：

```bash
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json WGPU_BACKEND=vulkan
python -m data.collect --episodes 70 --out data/datasets/v1        # 合成数据
python -m data.degrade --src data/datasets/v1 --dst data/datasets/v1_degraded   # 降质数据
python train.py --data data/datasets/v1 --model minivla --steps 6000 --batch 48 --out outputs/runs/minivla
python -m eval.run_eval --ckpt outputs/runs/minivla/ckpt_best.pt --episodes 20 --out outputs/eval/minivla --video
python -m analysis.ablations --steps 2000 --eval-eps 8 --jobs 2     # 基线 + 消融
python -m analysis.report && python -m analysis.failure_analysis
```

π0 后训练（单卡 24 GB 即可）：

```bash
bash scripts/setup_pi0_env.sh          # 依赖 / 权重 / 分词器 / 本地策略目录
python3 data/to_lerobot.py --src data/datasets/v2 --out data/lerobot/stack_color_blocks_v2
bash scripts/train_pi0.sh              # lerobot_train.py + PEFT LoRA
bash scripts/eval_pi0_gpu.sh <adapter_dir> outputs/eval/pi0_lora_r32 20
```

评测的随机种子固定（`--seed0`），但**不是逐位可复现**：lavapipe 软栅格每帧有约 12% 像素的
微抖动、物理有 1e-6 m 级抖动，同一 checkpoint 同 seed 重跑可能翻转边界回合（见
`docs/LIMITATIONS.md §6`、`docs/NOTES_DEBUG.md §16`）。因此结论以 20 回合平均分与阶段通过率为准。

## 6. SmolVLA 微调（开源基线，v2 数据）

对应交付物「选择一个开源 VLA 基线，用合成数据完成训练」，评测协议与 §2 完全一致：
seed 5000–5019、replan 8、步数上限 150、RoboChallenge `stack_color_blocks` rubric、随机初始位姿。

### 6.1 训练设置

| 项 | 值 |
|---|---|
| 基座 | `lerobot/smolvla_base`（SmolVLM2-500M 视觉语言主干 + 100 M action expert，合计 450 M） |
| 可训练参数 | action expert + state/action 投影；视觉塔冻结（`freeze_vision_encoder` + `train_expert_only`） |
| 输入 | `front` / `wrist` 双路 128×128 RGB + 21 维本体状态 + 语言指令（4 条模板） |
| 输出 | 7 维动作块（Δxyz 3 + Δrpy 3 + 夹爪 1），`chunk_size = 50`，每 8 步重规划 |
| 优化器 | AdamW，lr 1e-4，betas (0.9, 0.95)，weight_decay 1e-10，grad clip 10 |
| 学习率调度 | warmup 1000 步 + cosine 衰减（30000 步衰减到 2.5e-6） |
| batch / 总步数 | 16 / 8000（≈ 128k 样本，约 10 epoch） |
| 精度 / 峰值显存 | fp32 / 1.2 GiB（单卡 4090） |
| 吞吐 / 总时长 | 2.9–3.1 步/秒，约 45 分钟 |
| seed | 1000 |

### 6.2 训练曲线

![SmolVLA loss](figures/loss_smolvla.png)

原始数值：`outputs/smolvla_v2/loss.csv`（step、loss、EMA）。

0–2000 步 loss 由 0.354 降到 0.034（EMA 0.354 → 0.090）。

**如实说明**：2000 步之后的训练日志随 GPU 实例释放而丢失，因此曲线只覆盖前 1/4 训练过程。
2000 / 4000 / 8000 三档 checkpoint 均完整保留，评测复现不受影响。

### 6.3 评测结果（20 回合，随机初始位姿，含每回合视频）

| checkpoint | 成功率 | 平均得分 | 抓取 | 抓对颜色 | 放置 | 平均回合时长 | 产物 |
|---|---|---|---|---|---|---|---|
| 零样本 `smolvla_base` | 0% | 0.00 ± 0.00 | 0% | 0% | 0% | 15.0 s | `outputs/eval/smolvla_zeroshot` |
| 微调 2 000 步 | 0% | 0.38 ± 0.89 | 15% | 0% | 0% | 15.0 s | `outputs/eval/smolvla_2000`（20 段视频） |
| 微调 8 000 步 | 0% | 0.50 ± 1.50 | 10% | 10% | 0% | 15.0 s | `outputs/eval/smolvla`（20 段视频） |

### 6.4 失败分析

1. **放置阶段 0/20（两档 checkpoint 都是）**：2 000 步抓起 3/20 回合，8 000 步抓起 2/20 回合，全部停在「把方块搬到橙色方块顶面并松爪」这一段。所有回合都跑满 150 步，没有一次提前达标。
2. **颜色条件在更长训练后才生效**：2 000 步抓取率 15% 但抓对颜色 0%（抓到的是最近的块），8 000 步抓取率 10% 且全部是黄色——说明 4K–8K 之间模型才学会用语言指令选块。这与 MiniVLA 的语言消融结论一致（打乱指令后抓取颜色正确率明显下降）。
3. **抓取稳定性随步数下降（过拟合）**：抓取率 2 000 步 15% → 8 000 步 10%。139 集 × 10 epoch 对这个小数据量已偏多，建议 2–4K 早停。另外，此前单回合冒烟测试（seed 5000，抓取成功、得分 2.5）在 20 回合复跑里没有复现（同 seed 得分 0.0），单回合样本不足以下结论。
4. **跨策略族的共同瓶颈**：MiniVLA、π0-LoRA、SmolVLA 三个基线都是「能抓、不能放」，指向放置阶段的评分几何（落点偏差、堆叠高度容差）显著严于抓取，而脚本专家数据在放置段的可变性最低，策略在随机初始位姿下会把微小偏差逐渐放大。

### 6.5 复现

```bash
bash scripts/train_smolvla.sh                       # 8000 步微调（4090，约 45 min）
bash scripts/eval_smolvla.sh                        # 20 回合 + 视频（CPU，约 40 min）
CKPT=/opt/ckpt/smolvla_v2_002000/pretrained_model OUT=outputs/eval/smolvla_2000 bash scripts/eval_smolvla.sh
python3 -m analysis.loss_curve --log outputs/logs/train_smolvla_v2.log   # 重画 loss 曲线
```
