# 终版报告：MotrixSim `stack_color_blocks` 合成数据 + VLA 后训练

> 本文件合并了此前的 `RESULTS.md` / `FAILURES.md` 与 v0.5 的三份审计产物
> （失败归因、评分口径审计、分辨率探针），所有数字都能从 `outputs/` 里的原始记录重算。
> 重算命令：`python -m analysis.rescore_official && python -m analysis.failure_attribution && python -m analysis.rubric_audit`。

---

## 1. 任务与验收口径

**任务**：在 MotrixSim 中搭建与 RoboChallenge Table30 `stack_color_blocks` 对齐的仿真场景，用脚本专家采集合成数据，
选择一个开源 VLA 基线做后训练，在随机初始位姿下按官方评分规则评测 20 回合。

**评分（官方原文）**：

```
5 points: Grasp a block correctly.
5 points: Place the grasped block on top of another block.
```

`score = 5·[grasp] + 5·[place]`，`success = grasp ∧ place`，无重试扣分。
颜色正确性（抓对黄块 / 支撑块是橙块）与重试次数作为诊断项保留，不进入主分与 SR。

**验收对照**：

| 验收项 | 状态 | 证据 |
| --- | --- | --- |
| 场景对齐 + 合成数据 | ✅ | `sim/`、`data/datasets/v2`（139 集 @128）、`data/datasets/v3_256`（139 集 @256） |
| 选开源 VLA 基线并后训练 | ✅（能训练、能评测）／⚠️（仅部分得分，SR 未破 0） | SmolVLA 8000 步（原始 + 128 std-floor 重训 + 256 重训）、π0-LoRA 2000 步（权重已补回，Release `v0.11`） |
| 随机初始位姿评测、评分与原任务一致 | ✅ | `eval/run_eval.py`、`sim/env.py::score`、`analysis/rubric_audit.md` |
| 记录过程、保留交付物 | ✅（含事故说明） | π0 adapter 已重训并上传 `v0.11`；SmolVLA 完整 8000 步日志/曲线在 `v0.9`/`v0.10` 与 `outputs/logs/`；20 回合完整评测在 `outputs/eval/smolvla_stdfloor_20/` 与 `v0.13`；一次 OOM 事故导致 20 回合前 7 条仅存日志行+视频，见 §6.6.1 / §7 |
| README + 一键命令 | ✅ | 根目录 `README.md`、`scripts/run_all.sh` |
| 代码 / 数据集 / 训练产物 / 评测 / 总结 / 录屏 | ✅（录屏为对照片，见 §7） | Release `v0.6`–`v0.13`；`docs/REPORT.md`、`outputs/logs/`、`figures/` |

## 2. 场景与环境

| 项 | 值 |
| --- | --- |
| 机器人 | Franka Panda（MotrixSim 仓库自带 `assets/franka_emika_panda`） |
| 桌面 | 0.42×0.50 m，台面高 0.40 m |
| 方块 | 4.2 cm 立方，50 g，黄（目标）/ 橙（基底）/ 蓝（干扰），最小间距 0.10 m |
| 相机 | `front_cam`（第三人称，fovy 50°）+ `wrist_cam`（手部，fovy 78°） |
| 物理 | `timestep=0.002`（500 Hz），控制 10 Hz（`frame_skip=50`），单回合上限 150 步 |
| 渲染 | Mesa lavapipe 软件光栅化（`VK_ICD_FILENAMES=.../lvp_icd.json`、`WGPU_BACKEND=vulkan`） |

**机械臂偏差**：原任务为 **UR5 单臂 + Robotiq 夹爪**。任务书允许「机械臂使用仓库已有模型」，MotrixSim 发行包不含 UR5 MJCF，
故用 Panda 替代，其余（桌面几何、方块尺寸、双视角、动作空间、评分）对齐。
影响：7-DOF 冗余臂的动作分布、可达空间与 UR5 不同，**数据与策略不能直接迁移到真机 UR5**。

## 3. 数据

| 数据集 | 规模 | 分辨率 | 说明 |
| --- | --- | --- | --- |
| `v2` | 139 集 / 11,847 帧 | 128×128 | 主训练集，专家成功率 99.3%（140 集请求，1 集被质检丢弃） |
| `v3_256` | 139 集 / 11,881 帧 | 256×256 | 分辨率消融全量重采，139/139 通过质检（指令全部为第一条，评测时需固定 `--instruction`） |

每个 episode 一个 HDF5：`images/front`、`images/wrist`（uint8）、`proprio`（21 维）、`actions`（7 维）、`phases`（专家阶段），
属性含 `instruction`、`score`、`success`、`stages`、`init_blocks`/`final_blocks`（特权真值）。详见 `docs/DATA_CARD.md`。

采集脚本 `data/collect.py` 的可复现性已逐字段核对：同一 seed 下 `actions` / `proprio` / `phases` 与 v2 原始文件
**max|Δ| = 0.0**，`init_blocks` 完全一致，双路图像平均差异 0.2% 灰度（软件光栅非确定性）。

## 4. 方法

**动作空间**：末端增量 `[dx,dy,dz,dRx,dRy,dRz,gripper]`（归一化），`action_pos_scale=0.020 m`、`action_rot_scale=0.10 rad`，
DLS-IK（12 次迭代、阻尼 0.06）转 7 个关节位置目标。与 OpenVLA / π0 的 delta-EE 约定一致。

**脚本专家**：`PREGRASP → DESCEND → CLOSE → LIFT → TRANSFER → PLACE → OPEN → RETREAT → DONE` 状态机，
用特权方块位姿计算路点，`TRANSFER` 结束前重新读取橙块位置以修正漂移。

**抓持模型**：本构建下平行夹爪的接触摩擦无法稳定持有 50 g 方块（`docs/NOTES_DEBUG.md` §6），
抓取以「指间闭合 + 刚性相对约束」实现；放置仍是真实物理（自由落体 + 接触 + 稳定性判定）。

**开源基线**：

| 模型 | 训练配置 |
| --- | --- |
| SmolVLA | `lerobot==0.4.4`，冻结视觉编码器、只训 action expert（约 100 M / 450 M），bf16，batch 16，lr 1e-4，8000 步（实测 31 分 57 秒 / RTX 4090，4.17 step/s） |
| π0 | `lerobot/pi0_base` + LoRA r=32（2.77 M 可训），2000 步（实测 75 分 04 秒 / RTX 4090，2.25 s/step；adapter 11.1 MB，Release `v0.11`） |

**内部对照**：MiniVLA（2–5 M 参数，flow-matching 动作头，`models/minivla.py`），用于消融与可行性对照，
**不计入开源基线判定**。

## 5. 结果（官方口径，20 回合 / 随机初始位姿 / replan=8）

| 模型 | 类型 | SR | 平均分 | 抓取率 | 叠放率 | 旧口径均分 |
| --- | --- | --- | --- | --- | --- | --- |
| MiniVLA | 内部对照 | 10% | 3.50 ± 3.20 | 60% | 10% | 2.38 |
| MiniVLA-big（v2） | 内部对照 | 10% | 3.25 ± 3.27 | 55% | 10% | 2.52 |
| MiniVLA-big70 | 内部对照 | 5% | 4.00 ± 2.55 | 75% | 5% | 2.33 |
| MiniVLA-big + 位置编码 | 内部对照 | 5% | 3.75 ± 2.68 | 70% | 5% | 2.67 |
| **SmolVLA 8000 步** | **开源基线** | 0% | 0.00 | 0% | 0% | 0.00 |
| **SmolVLA 8000 步（128 std-floor 重训）** | **开源基线** | 0% | 1.00 ± 2.00 | 20%（4/20） | 0% | —（20 回合，见 §6.6.1） |
| **SmolVLA 8000 步（256 std-floor 重训，5 回合快筛）** | **开源基线** | 0% | 1.00 ± 2.00 | 20%（1/5，抓错颜色） | 0% | —（5 回合快筛，见 §6.6） |
| SmolVLA 零样本 | 开源基线 | 0% | 0.00 | 0% | 0% | 0.00 |
| π0-LoRA 2000 步 | 开源基线 | 0% | 1.00 ± 2.00 | 20% | 0% | 0.70 |

（旧口径 = 2.5×4 阶段 − 0.5×重试；`smolvla_smoke` 只有 1 回合、属冒烟测试，未列入。）

## 6. 诊断：为什么 0 分

### 6.1 失败归因（`analysis/attribution.md`）

以黄块中心为参考点，比较策略的末端轨迹与专家（`proprio[:,15:18]`）：

| 对象 | 到方块最小 xy 距离（中位） | 进入 3 cm 比例 | 最低末端 z |
| --- | --- | --- | --- |
| 脚本专家 | 1.4 mm | 100% | 0.419 m |
| SmolVLA 8000 | 77 mm | 30% | 0.418 m |
| SmolVLA 零样本 | 137 mm | 0% | 0.623 m |
| π0-LoRA | 86 mm | 20% | 0.409 m |
| MiniVLA（内部） | 63 mm | 35% | 0.410 m |

SmolVLA 8000 的 20 回合分类：**12 个从未靠近**（全程 >5 cm，且越走越远）、6 个到位但未建立抓持、2 个擦边。
零样本连下降都没有（末端最低 0.623 m，台面 0.44 m）。

→ **第一个断点在接近/定位**：策略没有学会把夹爪送到目标块上方；夹爪、放置阶段根本没被考到。

### 6.2 评分口径审计（`analysis/rubric_audit.md`）

| 检查 | 结果 |
| --- | --- |
| 假阴性（真的叠上却没给分） | **0 / 141 回合** |
| 假阳性（没叠上却给分） | 0 |
| 容差放宽 2 倍带来的额外成功 | 最多 1 个（SmolVLA 两组均为 0） |
| 正确示范的落点误差 | 中位 2.0 mm，容差 21/13 mm ≈ 11 倍余量 |
| 抓取成功但放置失败回合的偏差 | 中位 97–254 mm，比容差大一个数量级 |

→ **评分口径不是 0 分的原因**，无需放宽。

### 6.3 分辨率探针（`analysis/resolution_probe.json`）

| 相机 | 方块在 128×128 | 方块在 256×256 |
| --- | --- | --- |
| front | 7×6 px（33 px 面积） | 15×13 px（159 px） |
| wrist | 46×32 px（1254 px） | 155×151 px（5173 px） |

→ 第三人称视图里目标块只有个位数像素，属于**合理怀疑对象**；但腕部视图在 128 时已有 1254 像素，
所以「分辨率低」不能单独解释 0 分。256 数据重训后的模型已做 5 回合快筛（§6.6）：仍 0/5 成功、抓取 1/5
（且抓错颜色）、叠放 0/5，说明**分辨率不是唯一瓶颈，单独提高到 256 不足以让策略学会叠放**。

### 6.4 归一化体检（`analysis/norm_audit.md`）

SmolVLA 用数据集统计量做 MEAN_STD 归一化 `z = (x-mean)/std`。专家全程保持同一抓取姿态、
关节速度又很小，导致部分维度几乎不变，`std` 落到 1e-4～1e-5，归一化后幅度被放大 10–1000 倍：

| 通道 | std | 归一化后幅度 z |
| --- | --- | --- |
| `state[11]` joint_vel_4 | 2.3e-4 | [-17.4, **64.4**] |
| `state[13]` joint_vel_6 | 2.3e-5 | [-28.8, 18.2] |
| `state[7]` joint_vel_0 | 2.1e-4 | [-9.4, 23.9] |
| `action[5]` dRz | 7.4e-5 | [-9.2, 0.1] |
| `action[4]` dRy | 5.3e-3 | [-9.2, 0.1] |
| （对照）`action[0]` dX | 2.4e-1 | [-2.8, 2.5] |

28 个维度里 **12 个**属于近零方差。后果有两条：训练时这些维度主导 flow-matching 损失，
状态编码器收到的输入噪声被放大两个数量级；这足以解释"臂几乎不动 / 朝错误方向漂"。

**修正**：`data/to_lerobot.py --std-floor 0.05` 给 action 与 observation.state 的 std 设下限
（默认开启，本次重转时抬高 15 个维度）。训练与评测读取同一份 `meta/stats.json`，两端自动一致。

### 6.5 结论

0 分的主因按证据强度排序：

1. **归一化病态**（6.4，已定位、已修）：近零方差通道的 std 被 z-score 放大 10–1000 倍，
   训练损失被转动与速度维度主导，状态输入被噪声污染。
2. **观测信息量不足**（6.3）：第三人称视图里目标块只有 7×6 像素，需要 256px 数据重训验证。
3. **欠拟合**：139 条演示、8000 步、冻结视觉只训 action expert，容量与数据都偏紧。

已排除：评分口径（6.2 假阴性 0）、夹爪模型（专家 100% 抓取）。

下一步：用 256px 数据 + `--std-floor` 重训 → 若仍 0 分，再改观测（去掉 7 维关节速度，或改用 MIN_MAX）。

### 6.6 归一化修复后的重训验证（2026-12-18，RTX 4090）

| 项 | 结果 |
| --- | --- |
| 训练 | `v2`(128, 139 集) + `--std-floor 0.05`，SmolVLA 8000 步，31 分 57 秒（4.17 step/s），loss 0.341 → 0.007（Release `v0.9`） |
| 评测（5 回合快筛，seed 5000–5004） | **SR 0%**，平均分 **1.0 ± 2.0**，抓取率 **20%**（seed 5004 得 5.00 = Grasp 5 分、Place 0 分，150 步打满） |
| 评测（20 回合正式，seed 5000–5019） | 见 §6.6.1 |
| 评测（256px 重训模型 5 回合快筛，seed 5000–5004，Release `v0.14`） | **SR 0/5**，平均分 **1.0 ± 2.0**，抓取率 **20%**（seed 5004 得 5.00 = Grasp 5 分、Place 0 分，但抓的是非黄块、颜色诊断不通过），叠放 0/5；全部 150 步，墙钟 1911.3 s |

对照旧模型（40 回合）：抓取率 2/40 = 5%，20 回合里 12 个全程没靠近。
修复后 5 回合里有 1 次把黄块抓起并搬到橙块旁（末态间距 6.4 cm），说明修复方向有效。

**推理链路对齐检查**（`analysis/policy_check.py`，教师强制）：把数据集里的专家状态喂给策略做单步预测，
结果与专家动作几乎逐维一致——

| 帧 | 专家动作幅度 | 预测 mean\|err\| | chunk[0:4] 平均误差 |
| --- | --- | --- | --- |
| t=0 | 0.313 | 0.030 | 0.022 |
| t=20 | 0.236 | 0.005 | 0.006 |
| t=40 | 0.260 | 0.017 | 0.016 |

→ 相机键映射、归一化/反归一化、tokenizer 提示、动作单位全部对齐；失败不是评测链路错误，而是闭环 rollout 的误差累积（covariate shift）。

**256px 消融**：139 集 @256 同配置训练 8000 步完成（loss 0.332 → 0.007，Release `v0.10`）；
5 回合快筛（seed 5000–5004，`--img-size 256 --smolvla-data data/lerobot/v3_256`）结果 **SR 0/5（0%）、均分 1.00 ± 2.00、
抓取 1/5（seed 5004，Grasp 5 分但抓错颜色）、叠放 0/5**，5 个回合均跑满 150 步；产物在 `outputs/eval/smolvla_256_quick/`
与 Release `v0.14-256-quick-eval`（`episodes.json` + `summary.json` + 5 段视频）。20 回合正式评测未跑。
训练日志与 loss 曲线：`outputs/logs/train_smolvla_stdfloor.log` / `loss_smolvla_*.csv` / `figures/loss_smolvla_*.png`。

### 6.6.1 20 回合正式评测（seed 5000–5019，128px std-floor 重训模型）

**运行方式与事故（如实记录）**：为压进时间窗，20 回合先用两个进程拆成 5000–5009 / 5010–5019 并行，但本机是 4 核 8 线程（i5-1135G7），两进程互相争用使单回合从 ~6 min 拖到 ~12.7 min，遂停掉后半段只留 5000–5009 单跑；跑到第 7 回合（seed 5006，16:48:54）时宿主机内存不足，该进程被 OOM 杀掉（`rc=137`），`episodes.json` 未落盘，**前 7 回合只保留了逐回合日志行与 7 段视频**。随后改为单进程分片跑剩余 13 回合（5007–5019，带视频，每片独立落盘），并用 `analysis/merge_eval.py` 合并。
前 7 回合的日志行恢复结果（seed 5000–5006）：得分 `[0, 0, 0, 0, 5, 0, 0]`，SR 0/7，均分 0.71 ± 1.75，抓取 1/7（14.3%），叠放 0/7；seed 5004 得 5.00（Grasp 5 分）。其余 13 回合（5007–5019）已分片跑完并合并。

**20 回合最终结果（seed 5000–5019，官方口径 Grasp 5 + Place 5）**：得分序列 `[0,0,0,0,5,0,0, 0,0,5,0, 5,0,0,0, 0,0,0,5,0]`，
**SR 0/20（0%）**，均分 **1.00 ± 2.00**，**抓取 4/20（20%）**（seed 5004 / 5009 / 5011 / 5018 各得 Grasp 5 分），**叠放 0/20**；
20 个回合全部跑满 150 步（每回合策略时长 15.0 s）；合并记录见 `outputs/eval/smolvla_stdfloor_20/summary.json`、`episodes.json` 与 20 段视频，
发布在 Release `v0.13-stdfloor-20-full`。与修复归一化之前（原始 SmolVLA 8000 步：抓取 2/40）相比，抓取率有提升（4/20 vs 2/40），但仍没有一次完成叠放。

**可复现性备注**：同一 seed 在两次不同进程中并不保证逐位复现（CPU OpenMP / lavapipe 浮点归约顺序不同，闭环 rollout 会放大成不同轨迹：例如 seed 5000 在早前单跑中曾得 5 分、本次为 0 分）。因此评测结论以 20 个 seed 的统计量为准，而非单条 seed 重放。

## 7. 局限与未完成项

1. **开源基线未收敛成完整任务**：20 回合完整评测 SR 0/20、均分 1.00 ± 2.00、抓取 4/20（20%）、叠放 0/20（5 回合快筛 1/5、20 回合 4/20 抓取成功但均未叠放成功）；teacher forcing 证明推理链路无误，剩余差距是闭环协变量漂移。
2. **256px 重训模型只做了 5 回合快筛、未跑 20 回合**（Release `v0.10`）：快筛结果 0/5 成功、均分 1.00 ± 2.00、抓取 1/5（抓错颜色）、叠放 0/5（`outputs/eval/smolvla_256_quick/`，Release `v0.14-256-quick-eval`）；20 回合正式评测需要 `--img-size 256 --smolvla-data data/lerobot/v3_256 --instruction "Stack the yellow block on top of the orange block."`，本次时间窗内未跑。
3. **π0-LoRA 重训权重未重新评测**：只补回了 adapter（`v0.11`，2000 步，结构与之前一致）；其评测数字仍是此前那一轮的（SR 0%、均分 1.00±2.00）。
4. **20 回合前 7 条的记录不完整**：OOM 导致 `episodes.json` 丢失，只有日志行的 score/success/steps 和视频，没有 `stages` 明细、重试次数、末态位姿与末端轨迹；`summary.json` 里这些字段对 5000–5006 为 `null`/`log_only`。
5. **同一 seed 不保证逐位复现**（见 §6.6.1 备注）。
6. **机械臂是 Panda 而非 UR5**，数据与策略不能直接上真机。
7. **抓持为刚性约束**，演示中不含真实接触滑移噪声，策略学到的抓取比真机"容易"。
8. **渲染为软件光栅**，单回合评测策略时间 15 s，但墙钟约 6 min（4 核 CPU）。
9. **Demo 录屏**：`outputs/demo/demo.mp4` 是专家 vs 未收敛策略的对照，不代表策略已达标；20 回合完整视频（20 段）在 Release `v0.13`（`eval_smolvla_stdfloor_20_full.tgz`），前 7 段也在 `v0.12`。

## 8. 复现步骤

```bash
pip install -r requirements.txt                      # Python 3.11
sudo apt-get install -y mesa-vulkan-drivers ffmpeg
bash scripts/run_all.sh --quick                      # 冒烟：8 集 / 300 步 / 4 回合
bash scripts/run_all.sh                              # 全流程（MiniVLA 后端）
bash scripts/run_all.sh --backend smolvla --device cuda --train-steps 8000   # 开源基线（需 GPU）
```

数据与权重在 GitHub Release（见 `README.md` §6）；`data/collect.py` 可在无权重情况下从零重采。

## 9. 交付物清单

| 交付物 | 位置 | 状态 |
| --- | --- | --- |
| 代码（README + 一键命令） | 本仓库 main（含 `analysis/policy_check.py`、`analysis/merge_eval.py`） | ✅ |
| 合成数据集 + 数据卡 | `data/datasets/v2`（139@128）、`data/datasets/v3_256`（139@256）、`docs/DATA_CARD.md`；LeRobot 版 Release `v0.6` / `v0.7` | ✅ |
| 训练产物（checkpoint / 超参 / loss 曲线） | SmolVLA 原版 `09/10/04`、128 std-floor 重训 `v0.9`（720 MB + 完整日志/曲线）、256 重训 `v0.10`（720 MB + 日志/曲线）、π0-LoRA adapter `v0.11`（11.1 MB + 日志）、MiniVLA `06` | ✅ |
| 评测结果（得分、分阶段、成功/失败视频） | 历史 141 回合在 `outputs/eval/` 与 Release `12_outputs_full.tgz`；std-floor 重训 5 回合快筛在 `v0.10`；**20 回合完整评测（seed 5000–5019，含 20 段视频）在 `outputs/eval/smolvla_stdfloor_20/` 与 Release `v0.13`**（前 7 段另见 `v0.12`）；256px 重训模型 5 回合快筛在 `outputs/eval/smolvla_256_quick/` 与 Release `v0.14`（含 5 段视频） | ✅（前 7 条记录不完整，见 §6.6.1；256 只做快筛） |
| 总结文档 | 本文件 + `docs/METHOD.md`、`LIMITATIONS.md`、`GPU_RUNBOOK.md` | ✅ |
| Demo 录屏 | `outputs/demo/demo.mp4`（Release `v0.8`） | ⚠️ 3 段对照（MiniVLA 成功 / SmolVLA 失败 / π0 失败），策略未达标；另有 std-floor 重训模型的每回合视频（`v0.10` 快筛 5 段、`v0.13` 20 回合 20 段、`v0.14` 256 快筛 5 段） |
