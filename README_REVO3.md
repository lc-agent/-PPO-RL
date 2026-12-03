# Revo3 掌内 RL：训练、续训与仿真回放命令

本文件集中保存当前项目的常用命令。**标明“本机”的命令在笔记本运行；标明“服务器”的命令在 SSH 登录后的服务器运行。**

| 项目 | 当前配置 |
|---|---|
| 服务器 | `ssh -p 2219 lwc@192.168.201.253` |
| 服务器项目目录 | `/home/lwc/projects/wuji-mjlab` |
| 本机完整代码目录 | `/home/lwc/wuji-mjlab` |
| 服务器 Conda 环境 | `braincorl` |
| 任务 | `Revo3_Reorient`，右手 21 自由度掌内转方块 |
| 控制频率 | 50 Hz，物理步长 0.005 s，每个动作推进 4 个物理步 |
| 2026-12-02 核验的最终模型 | `logs/rsl_rl/revo3_reorient/2026-12-01_01-55-14_revo3_resume/model_19999.pt` |
| 模型状态 | 训练正常结束于 19999/20000；checkpoint 可读，参数有限 |

本机副本包含源码、Git 历史与子模块、Revo3 URDF/网格、原项目资源与转笔数据，以及本次最终模型和训练配置/日志。服务器 Conda 环境和安装包缓存没有复制为本机环境；下面的训练与回放命令使用服务器已安装的依赖。本机副本可用于查看、编辑和保存代码与模型。

## 1. 现在查看训练完成后的仿真效果

**本机终端 1：连接服务器并转发画面端口。** 如果已经在服务器终端中，直接执行后面的服务器命令，并在本机另开终端使用本节末尾的仅转发命令。

```bash
ssh -p 2219 -L 18080:127.0.0.1:18881 lwc@192.168.201.253
```

**进入服务器后：**

```bash
bash /home/lwc/projects/wuji-mjlab/scripts/play/play_revo3_latest.sh
```

脚本自动激活 `braincorl`，查找最新 Revo3 checkpoint，在物理 GPU 4 上启动一个独立仿真环境，使用保存的环境和网络配置回放策略。它不会继续更新网络参数。

**本机浏览器打开：<http://127.0.0.1:18080>。** 等待页面加载模型；按 Ctrl+C 结束服务器回放。保持 SSH 连接。

若训练/回放终端已经连接服务器，在**本机另一个终端**仅建立转发：

```bash
ssh -N -p 2219 -L 18080:127.0.0.1:18881 lwc@192.168.201.253
```

同一个本机端口保留一个转发连接即可。服务器 18881 端口也同时运行一个查看器。

### 改回放显卡或指定训练目录

以下在**服务器**执行：

```bash
# 改为物理 GPU 5
REVO3_PLAY_GPU=5 bash /home/lwc/projects/wuji-mjlab/scripts/play/play_revo3_latest.sh

# 固定查看这次完成的训练
REVO3_PLAY_GPU=4 \
REVO3_RUN_DIR=/home/lwc/projects/wuji-mjlab/logs/rsl_rl/revo3_reorient/2026-12-01_01-55-14_revo3_resume \
  bash /home/lwc/projects/wuji-mjlab/scripts/play/play_revo3_latest.sh
```

对应的完整 Python 回放命令为：

```bash
source /home/lwc/projects/wuji-mjlab/local/braincorl/activate.sh
CUDA_VISIBLE_DEVICES=4 python /home/lwc/projects/wuji-mjlab/scripts/play/watch_training.py \
  --run-dir /home/lwc/projects/wuji-mjlab/logs/rsl_rl/revo3_reorient/2026-12-01_01-55-14_revo3_resume \
  --task Revo3_Reorient \
  --host 127.0.0.1 \
  --port 18881 \
  --num-envs 1 \
  --device cuda:0
```

这里 `cuda:0` 是进程内部编号，对应 `CUDA_VISIBLE_DEVICES=4` 选中的物理 GPU 4。回放恢复训练时保存的配置，因此包含该配置中的观测噪声与扰动；这是观察训练条件下表现的入口，成功率需另做多次评测。

## 2. 从头启动一次新训练

以下在**服务器**执行。修改开头的参数即可；这段命令会新建一次训练。

```bash
source /home/lwc/projects/wuji-mjlab/local/braincorl/activate.sh

REVO3_GPU_IDS="[4,5]"       # [4] 单卡，[4,5] 双卡
REVO3_ENVS_PER_GPU=4096    # 每张卡的环境数
REVO3_ROLLOUT_STEPS=100    # 每环境每轮采样控制步数
REVO3_MINI_BATCHES=16      # 每轮数据拆分的 mini-batch 数
REVO3_LEARNING_EPOCHS=4    # 同一轮采样数据重复训练次数
REVO3_ITERATIONS=20000     # 这次从头训练的总轮数
REVO3_SAVE_INTERVAL=100

export LD_PRELOAD="/home/lwc/projects/wuji-mjlab/local/braincorl/nccl-2.27.3/nvidia/nccl/lib/libnccl.so.2${LD_PRELOAD:+:$LD_PRELOAD}"
export NCCL_CUMEM_HOST_ENABLE=0
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

python /home/lwc/projects/wuji-mjlab/scripts/train/train_rsl_rl.py \
  --task Revo3_Reorient \
  --gpu-ids "$REVO3_GPU_IDS" \
  --agent.logger tensorboard \
  --agent.upload-model False \
  --live-viewer True \
  --live-port 18881 \
  "env.scene.num_envs=$REVO3_ENVS_PER_GPU" \
  "agent.num_steps_per_env=$REVO3_ROLLOUT_STEPS" \
  "agent.algorithm.num_mini_batches=$REVO3_MINI_BATCHES" \
  "agent.algorithm.num_learning_epochs=$REVO3_LEARNING_EPOCHS" \
  "agent.max_iterations=$REVO3_ITERATIONS" \
  "agent.save_interval=$REVO3_SAVE_INTERVAL" \
  agent.checkpoint_keep_last=1 \
  agent.run_name=revo3_custom
```

上面的双卡配置每轮采样 `2 × 4096 × 100 = 819200` 条数据。增大环境数会增大每轮工作量；比较速度时同时关注 FPS、采样耗时、学习耗时与实际成功表现。

也可以使用已配置好 GPU 4、5 的快捷脚本：

```bash
bash /home/lwc/projects/wuji-mjlab/scripts/train/train_revo3_2gpu.sh \
  agent.max_iterations=20000 \
  agent.run_name=revo3_new_training
```

## 3. 加载最新模型继续训练

以下在**服务器**执行。脚本恢复网络、优化器和训练进度，并自动扣除已经完成的轮数。

```bash
source /home/lwc/projects/wuji-mjlab/local/braincorl/activate.sh

export REVO3_GPU_IDS="[4,5]"
export REVO3_ENVS_PER_GPU=4096
export REVO3_TOTAL_ITERATIONS=25000  # 累计总目标；不是再训练 25000 轮

bash /home/lwc/projects/wuji-mjlab/scripts/train/resume_revo3_latest.sh \
  agent.num_steps_per_env=100 \
  agent.algorithm.num_mini_batches=16 \
  agent.algorithm.num_learning_epochs=4 \
  agent.save_interval=100 \
  agent.checkpoint_keep_last=1 \
  --live-viewer True \
  --live-port 18881
```

当前最新模型编号为 19999，以上命令会继续约 5000 轮到累计目标 25000。以脚本打印的恢复点与追加轮数为准。它会先完整保存新运行目录中的恢复点，等两张卡均读取源文件后，再删除旧目录里的源 checkpoint。

`agent.checkpoint_keep_last=1` 表示当前运行目录只留最新文件；`0` 表示保留全部。每 100 轮保存并刷新一次画面，正常结束仍保存最终轮。新文件先原子写入成功，再删除旧模型。

## 4. 查看训练曲线

**服务器另一个终端：**

```bash
source /home/lwc/projects/wuji-mjlab/local/braincorl/activate.sh
tensorboard \
  --logdir /home/lwc/projects/wuji-mjlab/logs/rsl_rl/revo3_reorient \
  --host 127.0.0.1 \
  --port 6006
```

**本机另一个终端：**

```bash
ssh -N -p 2219 -L 16006:127.0.0.1:6006 lwc@192.168.201.253
```

浏览器打开 <http://127.0.0.1:16006>，查看目标到达次数、姿态误差、方块存活时间和奖励曲线。

## 5. 录制训练后仿真效果视频

以下在**服务器**运行。使用 `model_19999.pt` 的训练后策略，按标准 `play=True` 配置回放，关闭训练噪声与外部扰动。1500 个控制步对应约 30 秒，输出 1280×720 视频；不会进行 PPO 更新。

```bash
source /home/lwc/projects/wuji-mjlab/local/braincorl/activate.sh
CUDA_VISIBLE_DEVICES=4 python /home/lwc/projects/wuji-mjlab/scripts/record_video.py \
  --task Revo3_Reorient \
  --checkpoint-file /home/lwc/projects/wuji-mjlab/logs/rsl_rl/revo3_reorient/2026-12-01_01-55-14_revo3_resume/model_19999.pt \
  --num-envs 1 \
  --video-length 1500 \
  --video-height 720 \
  --video-width 1280 \
  --camera-distance 0.5 \
  --camera-lookat -0.10 0 0.60 \
  --video-dir /home/lwc/projects/wuji-mjlab/videos/revo3_trained_effect_20261202
```

服务器输出：`/home/lwc/projects/wuji-mjlab/videos/revo3_trained_effect_20261202/rl-video-step-0.mp4`。
画面上方悬浮方块为目标姿态示意，手掌中的方块为实际仿真物体。

复制到**本机**，在笔记本终端运行：

```bash
mkdir -p /home/lwc/wuji-mjlab/videos
scp -P 2219 \
  lwc@192.168.201.253:/home/lwc/projects/wuji-mjlab/videos/revo3_trained_effect_20261202/rl-video-step-0.mp4 \
  /home/lwc/wuji-mjlab/videos/revo3_trained_effect.mp4
```

## 6. 检查显卡和 checkpoint

**服务器：**

```bash
nvidia-smi
```

```bash
source /home/lwc/projects/wuji-mjlab/local/braincorl/activate.sh
python - <<'PY'
from pathlib import Path
root = Path('/home/lwc/projects/wuji-mjlab/logs/rsl_rl/revo3_reorient')
files = sorted(root.glob('*/model_*.pt'), key=lambda p: p.stat().st_mtime_ns)
print('模型数量:', len(files))
print('总大小 MiB:', round(sum(p.stat().st_size for p in files) / 1024**2, 2))
if files:
    print('最新模型:', files[-1])
PY
```

## 7. 本机查看、编辑和同步代码

**本机：**

```bash
cd /home/lwc/wuji-mjlab
git status --short
git submodule status
```

常用修改入口：

- `src/wuji_mjlab/assets/robots/revo3/`：机器人描述、网格、仿真驱动与初始抓握。
- `src/wuji_mjlab/tasks/reorient/config/revo3/`：Revo3 环境与 PPO 配置。
- `src/wuji_mjlab/tasks/reorient/reorient_terms.py`：观测、奖励、终止与课程。
- `scripts/train/`：训练及续训入口。
- `scripts/play/play_revo3_latest.sh`：自动选择最新模型的回放入口。
- `scripts/play/watch_training.py`：浏览器回放和自动加载策略。

本机修改不会自动改变服务器。单文件同步示例，在**本机**执行：

```bash
scp -P 2219 \
  /home/lwc/wuji-mjlab/src/wuji_mjlab/tasks/reorient/config/revo3/env_cfgs.py \
  lwc@192.168.201.253:/home/lwc/projects/wuji-mjlab/src/wuji_mjlab/tasks/reorient/config/revo3/env_cfgs.py
```

训练和回放都使用服务器源码；修改网络结构或观测布局后，需要重新核对旧模型兼容性。

## 8. 停止与恢复

在训练或回放终端按 Ctrl+C 停止。前台任务可能随 SSH 断开而退出；服务器关机后任务一定停止。保留最新 `.pt` 和 `params/`，重启后使用第 3 节的续训命令。

本机保存的 checkpoint 是复制时的快照；服务器后续继续训练产生的新模型需要再次复制。完整复制文件清单与 SHA256 见本机根目录的 `COPY_MANIFEST.json`。

当前范围为 Revo3 仿真训练与回放。Revo3 的 ONNX 导出身份信息和真机驱动仍需后续适配。
