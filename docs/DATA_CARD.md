# 数据卡：`stack_color_blocks` 合成演示数据集

本数据集由 MotrixSim 仿真 + 脚本化 IK 专家生成，用于桌面抓放任务（把黄块叠到橙块上）的行为克隆 / VLA 微调。

## 1. 版本一览

| 数据集 | 目录 | 规模 | 分辨率 | 用途 | 专家成功率 |
| --- | --- | --- | --- | --- | --- |
| **v2**（主） | `data/datasets/v2` | 139 集 / 11,847 帧 | 128×128 | 主训练集 | 99.3%（请求 140 集，丢弃 1 集） |
| **v3_256**（对照） | `data/datasets/v3_256` | 10 集 / 约 800 帧 | 256×256 | 分辨率消融的对照小样本 | 100%（10/10） |

两版的使用同一采集脚本与同一质检门限，唯一差别是相机分辨率（`--img-size`）。

## 2. 目录结构

```
<dataset>/
  episodes/ep_00000.hdf5 ...        # 每集一个文件
  dataset_info.json                 # 逐集 seed / 分数 / 阶段 / 步数 / 墙钟，含被丢弃的集（kept=false）
  qc_report.json                    # data/qc.py 的质检明细
```

## 3. 单集字段（HDF5）

| 键 | 形状 | dtype | 含义 |
| --- | --- | --- | --- |
| `images/front` | (T, H, W, 3) | uint8 | 第三人称 RGB（gzip-4） |
| `images/wrist` | (T, H, W, 3) | uint8 | 腕部 RGB（gzip-4） |
| `proprio` | (T, 21) | float32 | 7 关节角 + 7 关节速度 + 夹爪开度 + TCP 位置 3 + TCP 轴角 3 |
| `actions` | (T, 7) | float32 | `[dx,dy,dz,dRx,dRy,dRz,gripper]`，归一化 |
| `phases` | (T,) | int8 | 专家阶段 0–8（pregrasp…done） |

**属性**：`instruction`（语言指令）、`seed`、`score`（官方 5+5 口径）、`success`、`stages`（JSON：grasp / grasp_color / place / place_color）、
`init_blocks` / `final_blocks`（JSON，特权真值，仅供评测与专家使用，**不在观测里**）。

## 4. 采集配置

| 项 | 值 |
| --- | --- |
| 控制频率 | 10 Hz（物理 500 Hz，`frame_skip=50`） |
| 单集上限 | 150 控制步（15 s） |
| 相机 | `front_cam` fovy 50°、`wrist_cam` fovy 78° |
| 初始位姿 | 块在桌面区域 U(0.34–0.70, −0.22–0.22) 采样，最小间距 0.10 m，朝向 U(−π, π] |
| 专家 | IK 路点状态机，9 阶段，位置速度限幅 0.65、无噪声（`--noise 0`、`--xy-jitter 0`） |
| 域随机化 | v2 / v3_256 均**关闭**（`--domain-rand` 可开启：桌面颜色、光照、相机位姿、质量、摩擦） |
| 语言指令 | 4 条同义指令，按 `seed % 4` 分配：`Stack the yellow block on top of the orange block.` / `Place the yellow block on top of the orange block.` / `Pick up the yellow block and stack it onto the orange block.` / `Put the yellow cube on the orange cube.` |

## 5. 采集与质检

```bash
python -m data.collect --episodes 140 --out data/datasets/v2 --img-size 128
python -m data.collect --episodes 10  --out data/datasets/v3_256 --img-size 256
python -m data.qc --src data/datasets/v2 --out data/datasets/v2/qc_report.json
```

**入库门限**（`data/collect.py::passes_gate`）：四个 rubric 阶段全通过 **且** 步数 < 150，否则该集不落盘，
但仍记入 `dataset_info.json`（`kept=false`），保证专家成功率可审计。

**独立质检**（`data/qc.py`，6 项）：`success`、`score ≥ 10`、数值有限、双路图像非空白（灰度 std ≥ 2）、
夹爪行程 ≥ 0.2、长度在 30–400 帧内。

## 6. 已知偏差

1. **抓持模型**：该构建下平行夹爪的接触摩擦无法稳定持有 50 g 方块，抓取以「指间闭合 + 刚性相对约束」实现，
   因此数据中的抓取**不含真实接触滑移噪声**，比真机容易。
2. **专家**：使用特权方块真值，轨迹接近最优，缺少人类遥操作中的犹豫与纠错。
3. **机器人**：Franka Panda（7-DOF），原任务为 UR5（6-DOF）+ Robotiq；动作分布与可达空间不同，不能直接迁移真机。
4. **视觉**：桌面/光照/相机固定（除非开启域随机化），背景单一，迁移到真实场景有限。
5. **分辨率**：v2 的第三人称视图里目标块只有约 7×6 像素（`analysis/resolution_probe.json`）。

## 7. 建议用途与不含项

- **建议**：桌面操作的行为克隆、VLA 微调、评测协议验证、分辨率/域随机化消融。
- **不含**：力/触觉、深度图、多机器人形态、人类演示、真实场景影像。

## 8. 许可

全部数据由仿真生成，不含人类主体信息与真实场景影像，可自由用于研究与教学。
机器人模型来自 MotrixSim 仓库（Apache-2.0，见 `assets/LICENSE-MotrixSim-Apache2.0.txt`）。
