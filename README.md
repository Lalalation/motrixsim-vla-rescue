# MotrixSim VLA 合成数据 Demo — `stack_color_blocks`

在 MotrixSim 里搭一个与 RoboChallenge Table30 **Stack Color Blocks** 对齐的桌面抓放场景，用脚本化 IK 专家采集合成演示数据，
再用**开源 VLA 基线（SmolVLA / π0）**做后训练，按随机初始位姿、官方评分口径评测 20 回合。

> 渲染与物理 **CPU-only**（MotrixSim Rust 内核 + Mesa lavapipe 软件光栅化）；只有训练需要 GPU（实测 RTX 4090，bf16 峰值约 12 GB）。

---

## 一、与原任务的对齐情况

| 项 | 原任务（RoboChallenge Table30 / `stack_color_blocks`） | 本仓库 |
| --- | --- | --- |
| 任务 | stack one block on top of another | 同：黄块叠到橙块上 |
| 机械臂 | **UR5** 单臂 + Robotiq 夹爪 | **Franka Panda**（MotrixSim 仓库自带模型） |
| 观测 | 全局 RealSense RGB + 手眼 RealSense RGB | `front_cam` + `wrist_cam` 双路 RGB（同一双视角结构） |
| 动作 | 末端增量 | 末端增量 `[dx,dy,dz,dRx,dRy,dRz,gripper]`，DLS-IK 转关节 |
| 评分 | Grasp 5 分 + Place 5 分 | 同（见第二节） |
| 评测 | 随机初始位姿、多回合 | 随机初始位姿、20 回合、可换种子块重复 |

**关于机械臂的说明（重要）**：任务书允许「机械臂使用仓库已有模型」。当前 MotrixSim 发行包只带
`examples/assets/franka_emika_panda`，没有 UR5 的 MJCF 资产，因此这里**用 Panda 替代 UR5**，并把场景结构、
桌面几何、方块尺寸、双视角观测、动作空间与评分口径都对齐到原任务。Panda 是 7-DOF、比 UR5 多一个冗余自由度，
这会影响动作分布与可达空间，**属于已知偏差**，在 `docs/REPORT.md` 的「局限」里单列。若要严格换成 UR5，
需要额外的 UR5 MJCF + 夹爪资产，并重采全部数据（见 `docs/REPORT.md` §8）。

## 二、评分口径（与官方一致）

任务页原文只有两项：

```
5 points: Grasp a block correctly.
5 points: Place the grasped block on top of another block.
```

因此：

- `score = 5·[grasp] + 5·[place]`，`success = grasp ∧ place`（SR 口径）
- **无重试扣分**
- 抓取颜色 / 支撑块颜色 / 重试次数作为**诊断项**输出，不影响主分与 SR
- `place` 的判定：释放后黄块中心与橙块中心 `|Δxy| < 21 mm`、`|Δz − 42 mm| < 13 mm`，连续 3 拍（0.3 s）稳定

实现见 `sim/env.py::score` / `_update_rubric`，口径审计见 `analysis/rubric_audit.md`。

## 三、结果速览（官方口径）

同一评测器：随机初始位姿、`replan=8`、最多 150 控制步（15 s）、每回合存成功/失败视频。

| 模型 | 类型 | 回合 | SR | 平均分 | 抓取率 | 叠放率 |
| --- | --- | --- | --- | --- | --- | --- |
| MiniVLA（v1 数据） | 内部对照（自研，非开源基线） | 20 | 10% | 3.50 ± 3.20 | 60% | 10% |
| MiniVLA-big（v2 数据） | 内部对照 | 20 | 10% | 3.25 ± 3.27 | 55% | 10% |
| MiniVLA-big70 | 内部对照 | 20 | 5% | 4.00 ± 2.55 | 75% | 5% |
| MiniVLA-big + 位置编码 | 内部对照 | 20 | 5% | 3.75 ± 2.68 | 70% | 5% |
| **SmolVLA 8000 步** | **开源基线** | 20 | 0% | 0.00 | 0% | 0% |
| SmolVLA 零样本 | 开源基线 | 20 | 0% | 0.00 | 0% | 0% |
| π0-LoRA（2000 步） | 开源基线 | 20 | 0% | 1.00 ± 2.00 | 20% | 0% |

**直说**：开源 VLA 基线在 139 条演示上**没有训出可用策略**（SmolVLA 20 回合 0 抓取）。
失败归因（`analysis/attribution.md`）显示首个断点在**接近/定位**：12/20 回合夹爪从未进入方块 3 cm 内，
6/20 到了位置但没夹住；对比专家 11 步内进 3 cm、最近 1.4 mm。
评分口径审查（`analysis/rubric_audit.md`）证明**不是评分过严**：141 个回合中「真的叠上却没给分」的假阴性为 0，
容差放宽到 2 倍也只能多 1 个成功。
归一化体检（`analysis/norm_audit.md`）发现 **12/28 个通道是近零方差**，z-score 后幅度被放大 10–1000 倍
（`state[11]` 达 64、`action[5]` 达 9.2），训练损失被转动/速度维度主导——已在 `data/to_lerobot.py`
用 `--std-floor 0.05` 修正，待重训验证。

完整表、消融、失败分类见 `docs/REPORT.md`；历史口径（2.5×4 阶段 + 重试扣分）的对照列在
`analysis/official_rescore.md`。

## 四、快速开始

```bash
# 0) 依赖（Python 3.11；motrixsim 目前只有 Linux x86_64 的 cp311 wheel）
pip install -r requirements.txt
sudo apt-get install -y mesa-vulkan-drivers vulkan-tools ffmpeg

# 1) 一键全流程：自检 → 采集 → 质检 → LeRobot 转换 → 训练 → 评测 → 报告
bash scripts/run_all.sh                      # 默认 MiniVLA 后端，128px，140 集
bash scripts/run_all.sh --quick              # 冒烟版：8 集 / 300 步 / 4 回合
bash scripts/run_all.sh --backend smolvla --device cuda --train-steps 8000
```

分阶段执行（推荐先跑一次冒烟）：

```bash
python scripts/check_render.py                                   # 环境自检：相机 / IK / 脚本抓放
bash scripts/run_all.sh --stage collect --collect-eps 140 --img-size 128
bash scripts/run_all.sh --stage qc
bash scripts/run_all.sh --stage convert                          # HDF5 → LeRobot 数据集
bash scripts/run_all.sh --stage train --backend minivla --train-steps 6000
bash scripts/run_all.sh --stage eval  --backend minivla --eval-eps 20 --seed0 5000
bash scripts/run_all.sh --stage report                           # 官方口径重算 + 归因 + 口径审计
```

`run_all.sh` 的所有路径都由参数或环境变量给出（`PY` / `PY_SMOLVLA` / `EVAL_DEVICE` 等），没有硬编码家目录。
在没有 GPU 的机器上跑 `--backend smolvla` 之外的所有阶段都可以完成。

## 五、目录结构

```
sim/        MotrixSim 场景与物理：scene.py（MJCF 构建）、env.py（动作/IK/评分）、expert.py（脚本专家）
data/       collect.py（采集）、to_lerobot.py（转 LeRobot）、dataset.py、qc.py（质检）、datasets/（HDF5）
models/     MiniVLA（内部对照模型）
train.py    MiniVLA / BC 基线训练
eval/       run_eval.py（评分协议）、smolvla_runner.py、pi0_runner.py、video.py
analysis/   归因、口径审计、分辨率探针、loss 曲线、报告生成
scripts/    run_all.sh（一键）、train_smolvla.sh、eval_smolvla.sh、check_render.py、make_demo_video.py
docs/       REPORT.md（终版报告）、DATA_CARD.md、METHOD.md、LIMITATIONS.md、NOTES_DEBUG.md
assets/     franka_emika_panda（仓库自带模型）
```

## 六、数据与权重在哪

代码在 git 里；**HDF5 数据、checkpoint、评测视频**体积大，放在 GitHub Release
（`https://github.com/Lalalation/motrixsim-vla-rescue/releases`）：

| 资产 | 内容 |
| --- | --- |
| `07_datasets_v2.tgz` | 主数据集 v2：139 集 @128×128（双视角 RGB + 21 维本体 + 7 维动作 + 指令） |
| `09_smolvla_v2_008000.tar` | SmolVLA 8000 步 checkpoint（1.2 GB） |
| `10_smolvla_v2_004000.tar` / `04_..._002000.tar` | 中间 checkpoint |
| `06_minivla_weights.tar` | MiniVLA 内部对照权重 |
| `v3_256_analysis.tgz` | 256×256 小样本（10 集）+ 归因/口径审计产物 |
| `v0.6` / `v0.7` | LeRobot 数据集：128px / 256px（139 集，`--std-floor 0.05`），4090 可直接训练 |
| `v0.8` | outputs 全量（含 12-15 之后新增的 v3 评测视频、SmolVLA 日志、loss 曲线）+ `demo_stack_blocks.mp4` |
| `12_outputs_full.tgz` | 全部评测结果与视频（12-14 快照） |

数据格式与采集参数见 `docs/DATA_CARD.md`。

## 七、已知未完成项（如实列出）

1. **π0-LoRA 权重缺失**：早期 128 MB adapter 在释放 GPU 实例时丢失，需要重训约 75 分钟。
2. **SmolVLA 2000 步之后的训练日志丢失**：只剩 loss 曲线前 2000 步（`docs/figures/`）。
3. **开源基线未训出正分**：SmolVLA 20 回合 0 分。已定位到归一化病态（`analysis/norm_audit.md`，
   12/28 通道近零方差被放大 10–1000 倍）并在 `data/to_lerobot.py --std-floor` 修复，
   等 4090 就位后用 256px 数据重训验证。
4. **机械臂是 Panda 而非 UR5**（见第一节）。
5. **Demo 录屏**：`outputs/demo/demo.mp4`（Release `v0.8` 的 `demo_stack_blocks.mp4`，39 s / 520×288）
   是 3 段对照：MiniVLA 成功（10/10）、SmolVLA 8000 步失败（0/10）、π0-LoRA 失败（0/10）。
   开源基线尚未达标，因此这份 demo 只能证明"场景与评分可用、基线未收敛"，正分版本待重训后重录。
6. **256px 原始 HDF5（1.23 GB）未上传**：Release `v0.7` 的 LeRobot 包已包含全部观测（双路 RGB/状态/动作/指令），
   可直接训练；原始 HDF5 仅保留在本地，用于后续改转换参数时重来。

## 八、文档索引

| 文档 | 内容 |
| --- | --- |
| `docs/REPORT.md` | **终版报告**：方法、结果、失败归因、口径审计、局限与下一步 |
| `docs/DATA_CARD.md` | 数据集卡片：v2（139@128）与 v3_256（10@256） |
| `docs/METHOD.md` | 场景、动作空间、专家、评分协议、模型细节 |
| `docs/LIMITATIONS.md` | 渲染/抓持模型/性能等已知工程限制 |
| `docs/NOTES_DEBUG.md` | 踩坑记录（MotrixSim 构建、渲染、多进程） |
| `analysis/attribution.md` | 策略 vs 专家轨迹归因 |
| `analysis/rubric_audit.md` | 评分口径审计（是否过严） |
| `analysis/official_rescore.md` | 官方口径重算与旧口径对照 |
