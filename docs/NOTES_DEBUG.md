# 调试记录（给复现者排坑用）

按时间顺序记录把 MotrixSim 跑通时踩到的坑与结论，所有条目都在本环境（Ubuntu 22.04、无 GPU、5 核 CPU）复现过。

## 1. 渲染：默认 GL 后端不可用

现象：`RenderApp(headless=True)` 启动后 shader 编译报大量
`textureGatherOffset(...)` 相关 GLSL 错误，`PipelineLayout ... invalid`，截图全黑。

结论：该环境只有 Mesa 的 GL 软实现（llvmpipe），着色器编译失败。

解决：

```bash
sudo apt-get install -y mesa-vulkan-drivers vulkan-tools
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
export WGPU_BACKEND=vulkan
```

装完后 `vulkaninfo | grep driverName` 应出现 `llvmpipe`。

## 2. 第一帧永远是黑的

现象：`RenderCamera.capture()` 第一次返回的是空帧（均值约 99 的深灰），第二次开始正常。

结论：软渲染管线的第一帧是未初始化帧。

解决：`sim/env.py::_warmup()` 在 `launch` 后连续捕获若干帧并丢弃；`_render()` 里对每次 capture 最多轮询 60 次 `sync`。

## 3. `dof_pos` / `actuator_ctrls` 是拷贝语义

现象：`data.dof_pos[:7] = q` 之后再读，值没变；机器人完全不动。

结论：属性返回 numpy 拷贝。**必须整体赋值**：

```python
state = data.dof_pos.copy(); state[:7] = q
data.set_dof_pos(state, model)          # dof_pos
data.actuator_ctrls = np.array([...])   # ctrl（切片赋值会被静默丢弃）
```

这是本项目里最耗时的坑：早期"IK 不收敛"、"机械臂不动"全部由它导致。

## 4. Jacobian 的行顺序是 `[角速度(3); 线速度(3)]`

`IkChain.get_end_effector_jac()` 返回 6×7，但前 3 行是角速度、后 3 行是线速度（与常见 `[v; ω]` 相反）。用有限差分验证过：

```
numeric d(pos)/dq[:, 0] = [0, 0.554, 0]
analytic               = [0, 0, 1, 0, 0.65, 0]   # 前三位是 ω
```

`sim/env.py::_ik_to` 因此写为 `np.vstack([J[3:], 0.5 * J[:3]])`。

## 5. `end_effector_offset` 要求 7 维（位置 + 四元数）

```
IkChain(model, "hand", end_effector_offset=(0, 0, 0.1034, 0, 0, 0, 1))
```

## 6. 平行夹爪：接触存在但抓不住方块

现象：
- 指垫与方块在 `get_contacts()` 里可见接触；
- 但抬升瞬间方块滑落，指爪继续闭合到行程下限；
- 加大夹持力（肌腱伺服 100 → 1200，约 13 N）、方块摩擦 2.0 → 5.0、质量 50 g → 5 g，均无效。

排查：
- 平地摩擦测试正常（μ=1.0、1 m/s 初速滑行 4.7 cm 停下）；
- 方块-桌面接触正常；指垫-桌面接触正常（压入桌面时 depth ≈ 3 mm）；
- 原厂指垫（`fingertip_pad_collision_*`）与自建的显式方块指垫都试过，现象一致。

结论：本构建下「指垫-方块」接触未能提供可承载的切向力。

解决：抓取以「指间闭合 + 刚性相对位姿约束」实现（`sim/env.py::_update_carry`），
放置仍是真实物理（自由落体 + 接触 + 稳定性判定）。

## 7. 多进程采集会挂起

`multiprocessing` spawn + `RenderApp` 会卡死（父进程等待、子进程无输出）。
`data/collect.py` 保留 `--workers>1` 分支（其他环境可用），本环境用 `--workers 1` 顺序采集，
约 20–25 s/episode（双相机 128×128）。

## 8. MJCF include 与默认类

- 场景用 `<include file="panda_mounted.xml"/>` 引入机器人（topic 层合并 worldbody），
  机器人文件里若保留 `<option>` / `<visual>` 会与场景冲突，故构建时剔除；
- `<default class="...">` 嵌套类里的 `fingertip_pad_collision_*` 在本构建下接触行为异常（见 §6），
  因此改为显式 `<geom type="box" .../>`，参数可调（`SceneCfg.pad_scale`）。

## 9. 未支持的 MJCF 属性

`option@integrator/cone/impratio/ls_iterations`、`visual.global@offwidth/offheight`、
`quality@offsamples`、`material@specular/shininess` 会被解析器忽略并打印 warning，不影响运行。

## 10. 渲染完成事件可能超时，退化成黑帧（让评测结果假变差）

`_render()` 原本只轮询 60 次 `app.sync()`，超时就填全 0 黑图。单进程跑没问题，
但当 CPU 被别的任务占满时（本次 20 回合评测与 6 个消融训练并行），
capture 任务经常在 60 次同步内拿不到结果 → 策略看到黑帧 → 抓取率从 100% 掉到 55%。
解决：轮询上限提到 600 次，且超时回退到该相机**上一帧正常图像**（`_last_imgs`）而不是黑图。
教训：评测必须独占 CPU；并行任务要排在评测之后。

## 11. 流匹配采样的随机性会污染「可复现」的说法

`MiniVLA.act()` 用 `x ~ N(0, I)` 做 8 步 Euler，同一 checkpoint 同一 seed 两次评测会给出不同分数
（实测同一 seed 5003 一次 9.5 分、一次 3.5 分）。
解决：评测默认 `--sampler zeros`（先验取均值，确定性），并额外提供 `--no-seed-noise` 关闭
「按 episode 固定采样种子」，两种设置都可复现。

## 12. ffmpeg 没有 libx264

容器里的 ffmpeg 只带 `libopenh264` / `mpeg4` / AV1，直接 `-c:v libx264` 会报
`Unknown encoder 'libx264'`，代码会静默降级成 GIF（`outputs/eval/*/videos/*.gif`）。
解决：`eval/video.py` 按 `libx264 → libopenh264 → mpeg4` 顺序探测编码器，再不行才回落 GIF。

## 13. 租来的 RTX 4090 机器渲染不起来（wgpu 与旧 Mesa / 容器内 NVIDIA Vulkan）

为了把数据量和分辨率提上去，曾租过一台 RTX 4090（Featurize，Ubuntu 22.04 + 官方 PyTorch 镜像）。
结论是：**物理与训练没问题（CUDA 可用），但 `RenderApp` 起不来**，两条后端都失败：

| 后端 | 环境变量 | 现象 |
|---|---|---|
| Vulkan → lavapipe（本机可用的那套） | `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json` | `PanicException: Unable to find a GPU!`（`vulkaninfo` 能看到 `llvmpipe (LLVM 15.0.7)`，但 wgpu 的 `request_adapter` 返回 None） |
| Vulkan → 真卡 | 不设 ICD 变量（loader 自动枚举到 `NVIDIA GeForce RTX 4090`） | **段错误**（exit 139，no panic），`vulkaninfo --json` 同时报 `terminator_CreateInstance: Failed to CreateInstance in ICD 3. Skipping ICD` |
| GL | `WGPU_BACKEND=gl` | 与本机一样的着色器编译错误后 core dump（bevy 的 GL 后端要 `textureGatherOffset`） |

原因判断：
1. 该镜像的 Mesa 是 `23.2.1`（本机是 `25.2.8`）。lavapipe 在 23.x 上缺少 wgpu 所需的扩展/能力，
   wgpu 在过滤 adapter 时把它丢掉，于是只报「找不到 GPU」；升级 Mesa 失败（`ppa:kisak/kisak-mesa`
   加进去后 `apt-cache policy` 仍只有 23.2.1，说明该 PPA 没有 jammy 的包）。
2. 容器里 NVIDIA 的 Vulkan ICD 能被 loader 枚举（`/etc/vulkan/icd.d/nvidia_icd.json`）但创建 instance 就崩，
   属于镜像里 libnvidia-gl 与宿主驱动版本/设备 cgroup 的组合问题，不是我们的代码能绕的。

**结论**：在这类「Ubuntu 22.04 + 旧 Mesa + 无可用 NVIDIA Vulkan」的镜像上，`motrixsim` 的软渲/硬渲都不可用。
下次要租 GPU 跑渲染，先花 1 分钟验证这三条再决定：
```bash
vulkaninfo --summary | grep deviceName          # 要看到能创建 instance 的设备
python3 -c "import torch;print(torch.cuda.is_available())"
python3 scripts/check_render.py                 # 过不了就别租了
```
优先选 **Ubuntu 24.04 + Mesa ≥ 24** 的镜像（本机就是 25.2.8，lavapipe 可跑），或平台自己配好 NVIDIA Vulkan 的镜像。

## 14. GPU 机上遗留 8 路并行 xvfb 采集把 sshd 打挂（疑似 OOM）

现象：SSH 端口 TCP 能建连，但 `kex_exchange_identification: Connection closed by remote host`，即
sshd 在发 banner 前就断了；`ping/端口探测` 全通。回看 GPU 实例上 14:51 遗留了 8 个
`timeout 1800 xvfb-run -a python3 src/collect.py --pass 2 --seed-start i --episodes 1`，每个都要加载
一整份 MuJoCo/MotrixSim 场景 + 软件光栅器，合计可能吃掉 30–40 GB（机器 58 GB），叠加 14 GB 权重下载
的页缓存后把 sshd 挤死。

教训：
- 在远程机上**不要**为“验证渲染”起 N 路并行采集，验证只用 1 路、加 `timeout 120` 限时。
- 后台任务一律带 `timeout`，且启动后立刻确认不会自我并行。
- 训练机（GPU 只做训练）上不要跑渲染/采集，采集评测放本机 CPU。

## 15. π0（LeRobot 0.4.4）接入踩坑记录

| # | 现象 | 根因 | 解决 |
| --- | --- | --- | --- |
| 1 | `import lerobot.policies.pi0` 报 SIGILL/版本错误 | transformers 5.x 与 lerobot 0.4.4 不兼容 | 改回 lerobot 官方分支 `fix/lerobot_openpi`（transformers 4.53.3）；同时 `USE_TF=0` 避开系统 TF/numpy2 ABI 冲突 |
| 2 | `check_whether_transformers_replace_is_installed_correctly` 失败 | transformers 需要 lerobot 的 siglip 补丁 | 同上，用 `fix/lerobot_openpi` 分支 |
| 3 | 分词器 401（`google/paligemma-3b-pt-224` gated） | PaliGemma 词表需授权 | 改下载 `unsloth/gemma-2-2b` 的 `tokenizer.json`（同一 Gemma SentencePiece 词表，编码一致），并把 `policy_preprocessor.json` 里的 tokenizer 路径改成本地目录 |
| 4 | 加载 checkpoint 报 unknown processor | `lerobot/pi0_base` 的 `policy_preprocessor.json` 里有 0.4.4 未注册的 `relative/absolute_actions_processor` | 从 checkpoint 拷贝一份本地 base 目录，删掉这两个 step |
| 5 | `Missing/Extra features` | 数据集相机名 `observation.images.front/wrist` 与 π0 期望的 `base_0_rgb / left_wrist_0_rgb / right_wrist_0_rgb` 不一致 | `--rename_map` 把前两路改名，第三路靠 `empty_cameras=1` 由模型内部补 `mask=0` 的虚拟相机 |
| 6 | `torchcodec` 导入报缺 libav* | 容器 ffmpeg 版本不匹配 | `--dataset.video_backend=pyav` |
| 7 | `PI0Config.from_pretrained(dir)` 报 `type` 字段非法 | draccus 不认 LeRobot `save_pretrained` 写出的 `"type"` 标签 | 读 JSON 后 pop `type` 再 `draccus.parse(PI0Config, ...)`（`eval/pi0_runner.py:load_pi0_config`） |
| 8 | 推理报 `where expected condition to be a boolean tensor` | `observation.language.attention_mask` 必须是 bool | `.bool()` |
| 9 | `mat1 mat2 must have same dtype, Float vs BFloat16` | 模型 bf16、输入与 flow 初始噪声 fp32 | 输入 cast 到 bf16 + `torch.autocast("cuda", bfloat16)` |
| 10 | flow 采样随机、`randn` 每次结果不同 | π0 `sample_actions` 默认从 N(0,I) 采样 | 评测用 `noise=zeros`（与 MiniVLA 的 `--sampler zeros` 对齐，完全确定性） |
| 11 | GPU 机用 lavapipe 渲染 + CUDA 推理同进程：一回合 3–6 分钟且偶发 `The capture task has been closed` | CPU 被邻居进程抢占 + 软光栅极慢 | **拆开**：`scripts/pi0_remote_server.py` 在 GPU 机只做推理（0.64 s/次，7.2 GB 显存），本地 CPU 做渲染，经 SSH 端口转发调用（`eval/pi0_remote_runner.py`，`--pi0-remote`）；一回合 63 s |
| 12 | GPU 机没有 ffmpeg，视频保存报 `unknown file extension .mp4` | 容器未装 ffmpeg | `pip install imageio-ffmpeg` 并把自带二进制软链到 `~/bin/ffmpeg` + `PATH` |

## 16. 评测不是逐位可复现的：软件光栅器 + 物理求解的微小抖动

现象：同一条命令 `python -m eval.run_eval --ckpt outputs/runs/v3/ckpt_best.pt --episodes 1 --seed0 5018`
连跑两次，同一 seed 得分 **10.0 / 4.5 / 4.0**，成功/失败会翻。

定位（逐层隔离）：

| 检查 | 结果 |
| --- | --- |
| 模型前向（同一 obs 跑两次） | 完全一致，max diff = 0 |
| 物理（同 reset + 同动作序列跑两次） | 末端位姿差 1.4e-6 m，方块位姿差 3.7e-9 m（MotrixSim 物理多线程归约顺序） |
| 渲染（同一状态连拍两帧） | **12% 像素不同，最大差 107**（lavapipe 软光栅多线程 tiling 的顺序不固定） |
| 再 reset 一次后渲染 | 22% 像素不同（上面那点物理差异 + 渲染噪声叠加） |

结论：`--seed0` 固定的是**场景初始位姿**，但每帧图像本身带亚像素级栅格化噪声，
物理也带 1e-6 级抖动；本任务抓取/叠放对 1–2 mm 高度和几十毫秒时序很敏感，边界回合会被翻掉。

处理：
- 评测结果按「20 回合 + 报均值」呈现，并在文档里给出这条噪声说明（`docs/LIMITATIONS.md §6`）；
- 需要比较两个模型时看**平均分 / 阶段通过率 / 多个种子**，而不是单次成功率；
- 录 demo 时不要假设「某 seed 一定成功」，`scripts/make_demo_video.py` 改成
  「跑一遍 → 打印 `DEMO_RESULT ... success=True/False` → 成功才落盘」，失败就换 seed 重跑；
  实测 20 回合评测里命中的 seed 5018 重跑只拿到 4.0 分，最后是换到 **seed 5021**（第 21 次尝试，
  专家 10.0 / 策略 9.5）才录到成功回合；
- 早期 RESULTS 里写的「同一 checkpoint 逐位一致」不成立，已更正。

（附：`--sampler zeros` 的 MiniVLA 在这个噪声下，同一 checkpoint 的 20 回合成功率大概在 5%–10% 之间波动。）
