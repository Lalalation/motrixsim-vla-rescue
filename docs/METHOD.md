# 方法说明（Method）

本文件描述整条流水线：场景 → 专家数据 → 模型 → 评测协议，以及每一步与 RoboChallenge 原任务的对应关系。

## 1. 任务对齐

| 维度 | RoboChallenge `stack_color_blocks`（Table30） | 本项目 |
| --- | --- | --- |
| 指令 | "Stack the yellow block on top of the orange block." | 同一指令（训练集含 4 种同义改写） |
| 场景 | 桌面、黄色/橙色方块 + 干扰物 | 桌面 + 黄/橙/蓝三块（蓝为语义干扰物） |
| 机器人 | UR5 + 平行夹爪 | Franka Emika Panda（MotrixSim 仓库自带模型），见 §2 |
| 评分 | 2.5 抓取 + 2.5 颜色正确 + 2.5 叠放 + 2.5 颜色正确，重试 −0.5/次 | 同一 rubric，见 §5 |
| 初始位姿 | 人工摆放，每次不同 | 随机采样（位置 + 朝向），固定种子可复现 |

选 Panda 而非 UR5 的原因：题目允许「机械臂可直接使用 MotrixSim 仓库里已有的模型」，仓库只随附了 Panda 的完整 MJCF（含夹爪与网格）。Panda 与 UR5 同为 6/7 自由度桌面机械臂，任务语义（抓取—搬运—叠放）与评分协议不受影响；`sim/scene.py` 中的 `SceneCfg` 已把机器人挂载高度、桌面几何参数化，替换 UR5 只需替换 MJCF。

## 2. 仿真场景

场景由 `sim/scene.py` 在运行时生成 MJCF：

- **机器人**：`assets/franka_emika_panda/panda.xml` 在构建时被补丁化（`_patched_panda_xml`）：
  - 基座抬升到桌面高度（`SceneCfg.table_height = 0.40 m`）；
  - 在 `hand` 上挂一个腕部相机 `wrist_cam`；
  - 原厂指尖垫片替换为显式尺寸的方块垫片（`pad_scale` 可调）；
  - 夹爪肌腱伺服增益 `gripper_gain` 可调（默认 1200）。
- **桌面**：`table`（0.84 × 1.0 × 0.04 m，表面 z = 0.40 m），棋盘格贴图。
- **方块**：边长 4.2 cm、质量 50 g、摩擦 2.0、`condim=4`，`freejoint`。
- **相机**：`front_cam`（第三人称，约 1.3 m 外俯视 50° fovy）+ `wrist_cam`（手内，78° fovy），均 128×128。
- **光照**：主平行光 + 补光，`enable_shadow=False`（CPU 软渲染下不出阴影，见 LIMITATIONS）。

物理：`timestep = 2 ms`，控制频率 10 Hz（`frame_skip = 50`）。

### 域随机化
`SceneCfg` 提供开关：方块位置/朝向（默认开）、桌面颜色、光照强度与方向、相机位姿（`rand_table_color / rand_light / rand_cam`），用于「有无域随机化」消融。

## 3. 观测与动作

**观测**（策略可见，与真机部署一致）

| 字段 | 维度 | 说明 |
| --- | --- | --- |
| `images/front` | 128×128×3 uint8 | 第三人称 RGB |
| `images/wrist` | 128×128×3 uint8 | 腕部 RGB |
| `proprio` | 21 | 7 关节角 + 7 关节速度 + 夹爪开度 + TCP 位置(3) + TCP 轴角(3) |
| `instruction` | 文本 | 语言指令 |

方块真值位姿属特权信息，只用于专家与评分，**不进入策略观测**。

**动作**（7 维，频率 10 Hz）

```
a = [dx, dy, dz, dRx, dRy, dRz, gripper]  ∈ [-1, 1]^7
```

- 位置增量 × 0.02 m、姿态增量 × 0.10 rad；
- 末端目标位姿由增量累加得到，经**阻尼最小二乘 IK**（`sim/env.py::_ik_to`）转成 7 个关节位置目标，再由 Panda 的关节位置伺服跟踪；
- `gripper` 为夹爪开合速率（+1 张开 / −1 闭合），映射到肌腱执行器的 0–8 cm 开口。

采用末端增量动作而非关节角，是为了与 π0 / OpenVLA 的 delta-EE 控制约定一致，使动作空间与本体解耦。

> 注意：`SceneData.dof_pos` / `actuator_ctrls` 是拷贝语义，写回必须整体赋值（`data.actuator_ctrls = ...`），原地切片赋值会被静默丢弃。这在 `sim/env.py` 中已注释标注。

## 4. 专家数据

`sim/expert.py` 是一个 **IK 路点状态机**：

```
PREGRASP → DESCEND → CLOSE → LIFT → TRANSFER → PLACE → OPEN → RETREAT → DONE
```

- 路点由方块真值位姿算出（专家可用特权信息），三角波式速度限幅（`pos_speed`）；
- `TRANSFER` 结束时会**重新读取橙色方块当前位置**再下放，避免目标漂移导致叠歪；
- `ExpertCfg.noise_std` / `xy_jitter` 用于「专家轨迹质量」消融（加噪演示）。

采集脚本 `data/collect.py`：

- 逐 episode 重置随机初始位姿、跑专家、逐帧渲染；
- **自动质检**：未完成全部 rubric 阶段 / 超步数 / 方块掉出桌面的 episode 直接丢弃，并记录 `dataset_info.json`；
- 存储为 HDF5（每 episode 一个文件）：`images/front`、`images/wrist`、`proprio`、`actions`、`phases` + 指令与初始/最终位姿属性。

## 5. 评测协议（对齐官方 rubric）

`sim/env.py::_update_rubric` 实现官方的四段式评分：

| 阶段 | 分值 | 判定 |
| --- | --- | --- |
| 抓取 | 2.5 | 机器人取得方块控制权（夹爪闭合且方块处于指间 → 建立抓持） |
| 抓取颜色正确 | 2.5 | 被抓住的是**黄色**方块 |
| 叠放 | 2.5 | 释放后黄块静止于另一方块之上：`|Δxy| < 21 mm`（半块）且 `|Δz − 42 mm| < 13 mm`，连续 3 拍 |
| 叠放颜色正确 | 2.5 | 支撑块是**橙色**方块 |
| 重试 | −0.5/次 | 每个抓持事件计一次尝试，第 2 次起扣分 |

`success = 四个阶段全满足`；单回合上限 150 步（15 s 策略时间）。

`eval/run_eval.py` 输出：成功率、平均得分、平均回合时长、抓取/放置阶段成功率、四阶段各自通过率、平均重试次数，以及逐 episode 明细与视频（成功/失败分别命名）。

## 6. 模型

`models/minivla.py` 实现了一个 **SmolVLA / π0 风格的小型 VLA**：

```
2×RGB ──► CNN(32-64-96-128) ──► 2 view tokens ─┐
instruction ──► Embedding+mean-pool ──► token ─┼─► MLP ──► conditioning token (d=160)
proprio(21) ──► MLP ──► token ─────────────────┘
                     │
        ┌────────────▼─────────────┐
        │ Action expert (3 层 Transformer, H=16 动作 token) │
        │ flow matching: 学习 v = a − ε                    │
        └──────────────────────────┘
```

- **动作分块**：一次预测 16 步（1.6 s）动作，执行 8 步后重规划；
- **flow matching**：训练时 `x_t = (1−t)ε + t·a`，回归速度场 `a − ε`；推理用 8 步 Euler 积分；
  评测默认把先验初值取为 0（确定性采样，消除采样方差；`--sampler randn` 可切回随机先验）；
- 参数量 2.03 M，纯 CPU 可训练（见 README 的耗时）。

对照基线（同一骨干，只改一处）：

| 名称 | 差异 | 目的 |
| --- | --- | --- |
| `bc_l1` | 无 flow matching，直接 L1 回归动作块 | 生成式头 vs 确定性头 |
| `bc_nolang` | 去掉语言分支 | 语言是否被使用 |
| `bc_proprio` | 只有本体，无视觉无语言 | 视觉是否必要 |

## 7. 训练细节

- 行为克隆，AdamW，lr 3e-4（OneCycle），batch 48，6000 步，梯度裁剪 1.0；
- 动作与本体用数据集统计量标准化（`norm_stats.json`）；
- 按 episode 划分 train/val（9:1），val 上保存 `ckpt_best.pt`；
- 产物：`config.json`（含参数量与超参）、`loss.json`、`loss_curve.png`、`ckpt_best/last.pt`。

## 8. 开源 VLA 基线：π0（LeRobot 0.4.4）

主结果用**现成开源 VLA**：Physical Intelligence 的 **π0**，权重为 LeRobot 官方的 `lerobot/pi0_base`
（PaliGemma-3B 视觉语言骨干 + 300M action expert，flow matching 动作块，`chunk_size=50`），
用 LeRobot 官方训练入口 `lerobot_train.py` + PEFT/LoRA 在合成数据上后训练。

**与本任务的接口对齐**

| 项 | π0 原生 | 本任务 | 处理 |
| --- | --- | --- | --- |
| 相机 | 3 路（`base_0_rgb`, `left_wrist_0_rgb`, `right_wrist_0_rgb`） | 2 路（front, wrist） | `--rename_map` 前两路改名；第三路缺失，模型内部以 −1 图像 + `mask=0` 补位（`_preprocess_images`） |
| state | 32 维 | 21 维 | 数据集统计量 MEAN_STD 标准化后 pad 到 32 |
| action | 32 维 | 7 维（delta EE + 夹爪） | 同上，损失只算前 7 维（`forward` 裁剪） |
| 语言 | task 文本 | 4 条同义指令 | 追加 `\n`，右 pad 到 48 token |
| 图像 | 224×224 | 128×128 | 模型内部 `resize_with_pad_torch` + 归一到 [−1,1] |
| 重规划 | 训练块 50 | 评测同 MiniVLA | 每 8 步重规划（`--replan 8`），保证 rubric 一致 |

**训练配置**（`scripts/train_pi0.sh`，`outputs/pi0_lora_r32/`）

- 数据：`data/lerobot/stack_color_blocks_v2`（139 episode / 11847 帧，LeRobot v3，双视角 mp4）；
- 微调方式：PEFT LoRA r=32，目标模块用 π0 的官方默认
  （`gemma_expert` 的 attn `q/v` + `state_proj/action_in_proj/action_out_proj/action_time_mlp_*`），
  基座冻结；`dtype=bfloat16`、`gradient_checkpointing=true`；
- 优化：AdamW，lr 1e-4（cosine，warmup 100 → 1e-5），batch 16，2000 步，seed 1000；
- 资源：单张 RTX 4090 24 GB，峰值显存 12.3 GB，2.24 s/step，约 75 分钟；
- 评测：`scripts/eval_pi0_gpu.sh` → `eval/run_eval.py --pi0 <adapter_dir>`，与 MiniVLA 完全同一
  评测器、同一 20 个种子（5000–5019）、同一 rubric。也可以把 GPU 只当推理机：`scripts/pi0_remote_server.py`
  暴露 `/act`（JSON + base64 图像，0.64 s/chunk），CPU 侧 `eval/run_eval.py --pi0-remote http://127.0.0.1:8765`
  通过 SSH 端口转发调用，渲染仍走本地 lavapipe（约 63 s/回合）；噪声种子按 `(episode_seed, call_index)` 固定。

**为什么不是全量微调**：pi0_base 是 fp32 的 14 GB / 3.5B 参数，全参微调需要 7 GB(bf16 权重) + 7 GB
(梯度) + 14 GB(AdamW 状态) ≈ 28 GB 起，已超出 24 GB；LoRA + 冻结骨干 + 梯度检查点把它压到 12.3 GB。
