# π0 后训练分析（开源 VLA 基线）

主结果用**现成开源 VLA**：Physical Intelligence 的 **π0**（`lerobot/pi0_base`，PaliGemma-3B + 300M action expert，
flow-matching 动作块 `chunk_size=50`），通过官方入口 `lerobot_train.py` + PEFT **LoRA r=32** 在本项目合成数据
（`data/lerobot/stack_color_blocks_v2`，139 episode / 11847 帧）上后训练。

本文记录：为什么是这个配置、评测阶段发现的一个关键坑、以及当前分数偏低的原因拆解与下一步。

## 1. 为什么是 LoRA 而不是全参微调

| 方案 | 显存估算（bf16） | 4090 24 GB 是否可行 |
| --- | --- | --- |
| 全参微调 3.5 B | 7 GB 权重 + 7 GB 梯度 + 14 GB AdamW 状态 ≈ 28 GB+ | ✗ |
| LoRA（冻结基座）+ 梯度检查点 | 7 GB 权重 + ~0.5 GB adapter/优化器 + 5–8 GB 激活 ≈ **12.3 GB** | ✓ |

实测：4090 上 batch 16、`compact` 视图、`gradient_checkpointing=true`，峰值 **12.3 GB**，
**2.25 s/step**（2000 步 75 分钟）。可训练参数 **2.77 M / 3504 M**（0.08%），目标模块为 π0 官方默认：
`gemma_expert` 的 attn `q/v` + `state_proj / action_in_proj / action_out_proj / action_time_mlp_in/out`。

## 2. 评测链路：一个必须先修的坑（zeros vs randn 先验）

π0 的动作是 flow matching：训练时 `x_t = t·noise + (1-t)·action`，**noise ~ N(0, I)**；
推理时 `sample_actions` 同样从 `N(0, I)` 采样初始噪声，再对 10 步 Euler 积分。

为了「确定性」我最初把初始噪声固定成 **zeros**（对齐 MiniVLA 的 `--sampler zeros`），结果：
- 20 回合成功率 0%、平均分 0.70，π0 的动作幅度被压到接近 0（像「不敢动」）；
- 用训练集真实帧做离线诊断：同一帧上预测动作与专家动作的相关系数只有 **−0.25**；
- 换成官方 `randn`（**每个 episode 固定 seed，逐步可复现**）后，同一检查点的相关系数回到 **0.78–0.98**，
  抓取成功率从 0%（zeros）升到 20%。

原因：零噪声是训练分布之外的输入，网络对它输出的是「条件平均」而非「去噪后的动作」。
这条已写进 `docs/NOTES_DEBUG.md §15 #10`，评测入口 `eval/run_eval.py` 现在对 π0 默认 `--sampler randn`，
且 `RemotePi0Runner.set_seed()` 保证同一 episode 内每次重规划都用确定性的 `(seed, call_index)` 噪声。

## 3. 当前结果与归因

| 检查点 | 训练步数 | 成功率 | 平均分 | 抓取成功 | 抓对颜色 | 叠放成功 |
| --- | --- | --- | --- | --- | --- | --- |
| `pi0_lora_r32` step 2000（**本仓库评测使用的 checkpoint**） | 2000 | 0% | 0.70 ± 1.51 | 20% | 10% | 0% |
| 续训 2000→4000 | 2076（中止） | 未评测 | — | — | — | — |
| 对照：MiniVLA-big + 位置编码（4.83M，从零训练） | 20000 | 5% | 2.67 | 70% | 40% | 5% |

**归因：欠拟合 + 动作尺度。**

1. **epoch 太少**：11.8k 帧、batch 16 ⇒ 740 step/epoch，2000 步只有 **2.7 个 epoch**
   （训练日志的 `epch` 字段最终正是 2.70）。对比 MiniVLA 用同一份数据跑了 20000 步 × batch 48 ≈ 80 epoch。
2. **可训练参数只有 0.08%**，且只加在 300M 的 action expert 上；视觉语言骨干（PaliGemma-3B）完全冻结，
   把「128×128 的合成桌面画面 + 本任务 7 维 delta EE 动作」对齐起来，仅靠 expert 侧的低秩更新偏慢。
3. 诊断证据：用真实数据帧做离线对比（`/tmp/pi0_diag3.py`），**回合首帧**上预测与专家动作相关 0.96，
   但**中段帧**只有 0.6–0.8，说明模型「知道开局该往哪走」，但没学会完整的搬运—叠放轨迹。

> 注：2000→4000 的续训只跑到 **step 2076**（loss 仍为 0.186，衔接正常）就因远程 GPU 实例失联
> （SSH `kex_exchange_identification: Connection closed`）中止，因此**没有** 4000 步的 checkpoint，
> 也没有对应的评测数字。`docs/RESULTS.md` 里的 π0 行一律是 **step 2000** 的结果。

## 4. 已排除的因素（都验过，不是 bug）

- 动作 padding：`losses = losses[:, :, :original_action_dim]`，损失只在前 7 维上算，32 维 pad 不影响梯度；
- 相机对齐：`front_cam → base_0_rgb`、`wrist_cam → left_wrist_0_rgb`，第三路虚拟相机在模型内部以
  `mask=0` + −1 图补位；用 `LeRobotDataset[idx]` 直接喂 `predict_action_chunk` 的离线相关性已接近 1；
- 归一化：state/action 用数据集 `meta/stats.json` 的 MEAN_STD，与训练时一致（`policy_preprocessor.json`）；
- 分词器：Gemma SentencePiece 与 PaliGemma 同词表，`"pick up the red block\n"` 编码一致；4 条同义指令都追加 `\n`；
- 推理 dtype：模型 bf16、输入 bf16 + `torch.autocast`，无 matmul dtype 警告/报错；
- 推理耗时：单次 chunk 0.64 s（4090），云端推理 + 本地渲染 63 s/回合。

## 5. 继续提升的路线（按性价比排序）

1. **多训几轮**：2000 步明显没收敛（loss 0.186 仍在降）。本已续训（`--config_path` 断点恢复，补丁见
   `docs/NOTES_DEBUG.md §16`），但只多跑了 76 步就因远程实例失联中止；有卡时直接再跑
   `STEPS=4000 bash scripts/train_pi0.sh`（train 脚本自带 adapter 恢复逻辑）。
2. **加大 LoRA 覆盖**：把 `gemma_2b`（语言模型）的 `q/k/v/o` 与 `gate/up/down` 也纳入
   （`target_modules` 放宽），让语言/视觉侧适配合成画面；显存 +1 GB 左右。
3. **提高 LoRA 有效秩/缩放**：r=32 已用，可试 `lora_alpha=512`（alpha/r=16）以放大更新幅度。
4. **动作维度对齐**：本任务 7 维（3 平移 + 3 旋转 + 1 夹爪）已是 π0 的标准 7 维 EE 动作，可采用
   π0 官方 `delta action` 归一化（逐维 q01）替代全维 MEAN_STD，减少长尾动作的压缩损失。
5. **多任务/更多数据**：目前只有 139 条同分布演示；补到 300+ 条或加域随机化可望缓解过拟合小数据。
6. **评测协议**：π0 原生 `n_action_steps=50`（开环执行整块），本任务为对齐 MiniVLA 用 `replan=8`；
   可以两种都测，报告更完整。

## 6. 成本

| 项 | 值 |
| --- | --- |
| 单次 2000 步训练 | 75 分钟 × RTX 4090 |
| 20 回合评测（云端推理 + 本地渲染） | ~21 分钟，GPU 仅占 7.2 GB / 0.64 s 每次 |
| 云端总占用 | 约 4.5 小时（含环境搭建/试错） |
