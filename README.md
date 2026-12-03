# Revo3 PPO-RL：灵巧手强化学习适配与训练

[English](README_en.md) · [原版中文说明](README_zh.md) · [Revo3 服务器操作手册](README_REVO3.md)

本项目的主要工作是：在 **Wuji-MJLab** 的基础上，将灵巧手强化学习流程扩展适配到 **Revo3 右手（21 自由度）**，完成掌内方块翻转任务的 **PPO 训练与仿真回放验证**。训练基于 **mjlab / MuJoCo Warp + RSL-RL PPO**。

本项目基于 [Wuji Technology 的 wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) 扩展，保留上游代码、文档、许可证和 Git 历史，增加 Revo3 模型适配、训练配置、断点管理与浏览器实时查看功能。

## Revo3 强化学习效果

[![Revo3 右手掌内方块翻转：训练后策略仿真回放](docs/assets/revo3-trained-effect.gif)](docs/assets/revo3-trained-effect.mp4)

**[播放 / 下载完整效果视频（MP4，30 秒，1280×720）](docs/assets/revo3-trained-effect.mp4)**

上图自动循环展示训练后策略的仿真效果，来自 `Revo3_Reorient` 的 `model_19999.pt`。回放使用 `play=True`，不更新网络参数；画面上方悬浮方块表示目标姿态，手掌中的方块是实际仿真物体。[录制参数与模型校验信息](docs/assets/revo3-trained-effect.json)。

## 已训练权重与配套配置

**首页视频对应的权重与配置已随仓库提供**：[model_19999.pt](pretrained/revo3_reorient/model_19999.pt)（约 11 MB）· [训练与环境配置](pretrained/revo3_reorient/params) · [回放及续训说明](pretrained/revo3_reorient/README.md)。

克隆并安装依赖后，无需从头训练即可查看策略：

```bash
pixi run python scripts/play/watch_training.py \
  --task Revo3_Reorient \
  --run-dir pretrained/revo3_reorient \
  --host 127.0.0.1 --port 18881 --num-envs 1 --device cuda:0
```

打开 `http://127.0.0.1:18881`。`params/` 包含原始 `agent.yaml`、`env.yaml` 与 `viewer.pkl`；文件校验值见 [SHA256SUMS](pretrained/revo3_reorient/SHA256SUMS)。

## 本项目的 Revo3 扩展

- **机器人模型适配**：引入 Revo3 URDF 和网格，完成 MJCF 转换、21 维关节动作映射、仿真驱动与初始抓握配置。
- **RL 任务适配**：复用上游掌内方块翻转框架，为 Revo3 配置环境、观测、动作与 PPO 训练参数。
- **训练流程完善**：支持多 GPU 训练、断点续训、checkpoint 原子保存与保留数量控制。
- **训练效果展示**：支持浏览器实时查看、训练后策略回放与视频录制。

## 功能与支持范围

| 任务 | 机器人 | 当前范围 |
|---|---|---|
| `Revo3_Reorient` | Revo3 右手，21 自由度 | 仿真、PPO 训练、续训、浏览器回放、视频录制 |
| `WujiHand_Reorient` | Wuji Hand 1 右手 | 方块翻转训练及上游真机部署 |
| `WujiHand2_Reorient` / `WujiHand2_Reorient_50Hz` | Wuji Hand 2 右手 | 方块翻转训练及上游真机部署 |
| PenSpin（用 `list-envs` 查看任务 ID） | Wuji Hand 2 右手 | 参考动作跟踪、训练及上游真机部署 |

Revo3 使用 50 Hz 控制频率、0.005 s 物理步长、每动作 4 个物理步，操作 54 mm、120 g 方块。Revo3 的 ONNX 导出身份信息及真机驱动仍需适配；上游 Wuji 真机部署流程不能直接用于 Revo3。

## 环境与安装

- Linux x86_64，Python 3.11。
- NVIDIA GPU 与支持 CUDA 12.8 的驱动；训练规模需根据显存调整。
- 上游提供 `pixi.toml` / `pixi.lock`，标准安装方式为 pixi ≥ 0.72。
- 既有 Revo3 服务器使用 Conda `braincorl` 验证过，相关说明是该服务器的操作记录，仓库不包含这个 Conda 环境。

```bash
# 已有 pixi 时跳过前两行。
curl -fsSL https://pixi.sh/install.sh | bash
export PATH="$HOME/.pixi/bin:$PATH"

git clone --recurse-submodules https://github.com/lc-agent/-PPO-RL.git
cd -- -PPO-RL
pixi install
pixi run list-envs
```

若克隆时未初始化子模块：

```bash
git submodule update --init --recursive
```

Wuji 模型来自 `src/wuji_mjlab/assets/robots/wuji-description` 子模块。Revo3 URDF、网格、标定数据、生成的 MJCF 已随代码提供，位置为 `src/wuji_mjlab/assets/robots/revo3/`。

`pyproject.toml` 中运行依赖列表为空，直接 `pip install -e .` 不会安装完整训练环境；依赖版本以 `pixi.toml` 和锁文件为准。

## Revo3 从头训练

在仓库根目录执行。以下单卡示例使用物理 GPU 0；先用较小环境数确认显存和运行状态，再扩大规模。

```bash
pixi run python scripts/train/train_rsl_rl.py \
  --task Revo3_Reorient \
  --gpu-ids "[0]" \
  --agent.logger tensorboard \
  --agent.upload-model False \
  --live-viewer True \
  --live-host 127.0.0.1 \
  --live-port 18881 \
  env.scene.num_envs=1024 \
  agent.num_steps_per_env=100 \
  agent.algorithm.num_mini_batches=16 \
  agent.max_iterations=5000 \
  agent.save_interval=100 \
  agent.checkpoint_keep_last=1 \
  agent.run_name=revo3_demo
```

本机浏览器打开 `http://127.0.0.1:18881`。远程服务器训练时，在本机执行下列端口转发，将 `USER` 和 `SERVER` 替换为实际登录信息：

```bash
ssh -N -L 18080:127.0.0.1:18881 USER@SERVER
```

然后访问 `http://127.0.0.1:18080`。查看器跟随已经保存的 checkpoint，每次保存后刷新策略；训练退出时随附查看器也会关闭。

双卡使用 `--gpu-ids "[0,1]"`。`env.scene.num_envs` 是每卡环境数；两卡、每卡 4096 环境、100 个 rollout 步，每轮共采样 `2 × 4096 × 100 = 819200` 条数据。NCCL 配置取决于机器，服务器专用设置见 [完整操作手册](README_REVO3.md)。

## Checkpoint、续训与回放

训练输出位于 `logs/rsl_rl/revo3_reorient/<时间戳_运行名>/`。保留整个运行目录中的最新 `model_*.pt` 和 `params/`，便于恢复网络、环境与训练配置。

`agent.checkpoint_keep_last=1` 只保留当前运行中的最新编号 checkpoint；设为 `0` 保留全部。保存采用先写临时文件再原子替换的方式，成功后才清理旧文件。

手动续训示例（替换运行名和模型编号）：

```bash
pixi run python scripts/train/train_rsl_rl.py \
  --task Revo3_Reorient \
  --gpu-ids "[0]" \
  --agent.logger tensorboard \
  --agent.upload-model False \
  --agent.resume True \
  --agent.load-run "YOUR_RUN_DIRECTORY_NAME" \
  --agent.load-checkpoint "model_1000.pt" \
  agent.max_iterations=1000 \
  agent.checkpoint_keep_last=1
```

这里 `agent.max_iterations` 是本次追加的训练轮数。自动计算累计预算的 `resume_revo3_latest.sh` 是原服务器快捷脚本，依赖未入库的 `local/braincorl/activate.sh` 及服务器 NCCL 库，默认 GPU 为 `[4,5]`；新机器应使用上述 Python 入口，或先适配快捷脚本。

独立浏览器回放：

```bash
pixi run python scripts/play/watch_training.py \
  --task Revo3_Reorient \
  --run-dir logs/rsl_rl/revo3_reorient/YOUR_RUN_DIRECTORY_NAME \
  --host 127.0.0.1 --port 18881 --num-envs 1 --device cuda:0
```

视频录制：

```bash
pixi run python scripts/record_video.py \
  --task Revo3_Reorient \
  --checkpoint-file logs/rsl_rl/revo3_reorient/YOUR_RUN_DIRECTORY_NAME/model_1000.pt \
  --num-envs 1 --video-length 1500 \
  --video-height 720 --video-width 1280 \
  --video-dir videos/revo3
```

无显示器渲染需要可用的 EGL/驱动环境。录制器找不到系统 FFmpeg 时会使用 `imageio_ffmpeg`，需在环境中安装该可选依赖。

训练曲线：

```bash
pixi run tensorboard --logdir logs/rsl_rl/revo3_reorient --host 127.0.0.1 --port 6006
```

## Wuji 原版任务与外部资源

| 任务 | 搭建 | 训练 | 真机部署 |
|---|---|---|---|
| [方块翻转](src/wuji_mjlab/tasks/reorient/README_zh.md) | [搭建](src/wuji_mjlab/tasks/reorient/docs/setup_zh.md) | [训练](src/wuji_mjlab/tasks/reorient/docs/train_zh.md) | [部署](src/wuji_mjlab/tasks/reorient/docs/deploy_zh.md) |
| [转笔](src/wuji_mjlab/tasks/pen_spin/README_zh.md) | [搭建](src/wuji_mjlab/tasks/pen_spin/docs/setup_zh.md) | [训练](src/wuji_mjlab/tasks/pen_spin/docs/train_zh.md) | [部署](src/wuji_mjlab/tasks/pen_spin/docs/deploy_zh.md) |

上游 [v2026.10.22 资源发布页](https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.10.22) 提供硬件工装、预训练模型、转笔轨迹和 recipe 等额外资源，按各任务文档安装。

本仓库上传源码、机器人描述与仿真资源，在 `docs/assets/` 提供演示视频及动图，并在 `pretrained/revo3_reorient/` 提供演示对应的权重与配置。其他 `logs/`、`videos/`、本地环境、训练产物及转笔原始轨迹仍遵循 `.gitignore`。Wuji 原版任务的模型和轨迹请按上游文档另行下载。`COPY_MANIFEST.json` 是原始本机复制快照记录，不代表本次 Git 上传文件清单。

## 目录结构

```text
src/wuji_mjlab/
  assets/robots/revo3/       Revo3 URDF、网格、MJCF、驱动与初始姿态
  assets/robots/wuji-description/  Wuji 模型 Git 子模块
  tasks/reorient/           方块任务、奖励、课程、各手型配置
  tasks/pen_spin/           转笔任务与轨迹处理
  rl/                       PPO runner、日志及导出
  utils/                    配置、checkpoint、浏览器查看工具
scripts/train/              训练与服务器续训入口
scripts/play/               回放与浏览器实时查看
scripts/convert_revo3.py     Revo3 URDF → MJCF 转换
scripts/record_video.py     策略视频录制
deploy/                     Wuji 真机部署、相机与通信代码
pretrained/revo3_reorient/   已训练权重、配套配置与校验值
tests/                      Revo3、checkpoint 和 viewer 回归测试
docs/                       训练、模型适配与实时查看说明
```

## 检查与常见问题

```bash
# 在已安装完整依赖的环境中运行测试。
pixi run python -m pytest tests

# 查看任务与命令参数。
pixi run list-envs
pixi run python scripts/train/train_rsl_rl.py --task Revo3_Reorient --help
```

- **找不到机器人模型**：确认子模块初始化完成，且 Revo3 模型目录完整。
- **显存不足**：减小 `env.scene.num_envs`，关闭实时查看器或降低 GPU 上的并发任务数。
- **浏览器无法访问**：确认端口转发正确，查看运行目录的 `viewer.log`，并避免多个查看器占用同一端口。
- **没有 checkpoint**：回放发布的 Revo3 权重时指定 `--run-dir pretrained/revo3_reorient`；使用其他运行目录时需先完成训练保存或复制匹配的 checkpoint。
- **快捷脚本找不到 activate.sh**：该脚本面向原服务器，在新机器使用 `pixi run python ...` 入口。
- **旧权重无法加载**：核对手型、关节顺序、观测维度与网络结构，保留对应 `params/`。

更详细记录见 [Revo3 训练说明](docs/revo3_training_zh.md)、[边训练边查看](docs/live_training_zh.md)、[模型适配说明](docs/revo3_compatibility_zh.md)。其中的 IP、绝对路径、GPU 编号、历史模型名和验证结果属于原服务器记录，使用时需替换为自己的配置。

## 许可与致谢

代码保留上游 Apache-2.0 许可，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。Revo3 描述资源的许可见 [模型 LICENSE](src/wuji_mjlab/assets/robots/revo3/data/description/LICENSE)。感谢 Wuji Technology、mjlab、MuJoCo Warp、RSL-RL 及相关开源贡献者。

```bibtex
@software{wuji2026mjlab,
  title={Wuji-MJLab: RL Training for Wuji Hand Dexterous Manipulation},
  author={{Wuji Technology}},
  year={2026},
  url={https://github.com/wuji-technology/wuji-mjlab}
}
```
