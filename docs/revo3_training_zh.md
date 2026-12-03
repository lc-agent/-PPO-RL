# Revo3 掌内 RL 训练（SIM）

任务 **`Revo3_Reorient`** 使用你的 Revo3 右手模型，21 维关节位置动作，完成掌内方块目标姿态翻转。环境、代码及模型已同步至服务器，本任务暂不需要你补充其他文件。

## 断点续训与模型保留（2026-12-01 更新）

现在默认每 **100 轮 PPO** 保存一次，当前训练目录仅保留最新的一个 `model_*.pt`。先写临时文件、同步到磁盘并原子发布成功，再删除旧模型；写入失败不会删除最后一个可用模型。正常训练结束仍会保存最终轮。

服务器已有断点时，直接运行：

```bash
bash /home/lwc/projects/wuji-mjlab/scripts/train/resume_revo3_latest.sh
```

默认使用 GPU `[4,5]`、每卡 4096 环境、每环境每轮 100 个控制步、16 个 mini-batch。脚本自动寻找最新 Revo3 checkpoint，恢复网络、优化器和训练进度，并计算继续到总预算 25000 轮所需的追加轮数，不会再追加整整 25000 轮。启动后先在新目录完整保存恢复点，再删除旧目录中的源 checkpoint，因此这条续训链也只保留一个模型。

可通过环境变量调整，例如：

```bash
REVO3_GPU_IDS="[4,5]" REVO3_ENVS_PER_GPU=4096 REVO3_TOTAL_ITERATIONS=25000 \
  bash /home/lwc/projects/wuji-mjlab/scripts/train/resume_revo3_latest.sh
```

每 100 轮保存后浏览器会刷新策略，当前速度下约为十多分钟。训练入口的 `agent.checkpoint_keep_last=1` 控制保留数量；`0` 表示保留全部。只留最新时，历史模型下拉框不再提供已删除的权重。

保存文件还包含课程系数和总训练进度。旧断点可读取同目录 `params/resume_state.json` 中记录的课程值。恢复后仿真回合重新初始化，网络与优化器继续使用保存的状态。

## 直接启动

在本机终端连接服务器，同时建立画面端口转发：

```bash
ssh -p 2219 -L 18080:127.0.0.1:18881 lwc@192.168.201.253
```

进入服务器后，在同一个终端依次执行：

```bash
source /home/lwc/projects/wuji-mjlab/local/braincorl/activate.sh

python /home/lwc/projects/wuji-mjlab/scripts/train/train_rsl_rl.py \
  --task Revo3_Reorient \
  --gpu-ids "[1]" \
  --agent.logger tensorboard \
  --agent.upload-model False \
  --live-viewer True \
  --live-port 18881 \
  env.scene.num_envs=1024 \
  agent.max_iterations=5000 \
  agent.save_interval=100 \
  agent.checkpoint_keep_last=1 \
  agent.run_name=revo3_palm_v1
```

在本机浏览器打开 **<http://127.0.0.1:18080>**。保持该 SSH 终端连接。
激活脚本会加载 Conda `braincorl`、进入项目目录并启用 EGL 无显示器渲染。
`--gpu-ids "[1]"` 指服务器物理 GPU 1，已用这张卡完成验证；若之后换卡，修改该数字即可。

画面持续播放当前已保存策略；每 100 轮保存一次权重后自动切换到新策略。
要逐轮刷新，将 `agent.save_interval=100` 改成 `agent.save_interval=1`；保持 `agent.checkpoint_keep_last=1` 时仍只保留最新文件。
初次初始化需要等待 MuJoCo/Warp 内核准备。可在页面选择历史 checkpoint，或关闭自动跟随以观察固定阶段。

## 训练结果与回放

终端会打印本次完整运行目录，位置为：

```text
/home/lwc/projects/wuji-mjlab/logs/rsl_rl/revo3_reorient/时间戳_revo3_palm_v1/
```

其中 `model_*.pt` 是权重，`params/` 保存环境与网络配置，`viewer.log` 和 `viewer-status.json` 记录实时查看器运行状态。训练结束时附带的查看器会关闭。

需要单独回放时，在已激活 `braincorl` 的服务器终端执行下列命令；将 `--run-dir` 改为要看的实际运行目录。下面是清理后保留断点的原目录；续训后模型会移至终端打印的新目录，需要相应修改：

```bash
CUDA_VISIBLE_DEVICES=1 python /home/lwc/projects/wuji-mjlab/scripts/play/watch_training.py \
  --run-dir /home/lwc/projects/wuji-mjlab/logs/rsl_rl/revo3_reorient/2026-11-30_10-07-42_revo3_custom \
  --host 127.0.0.1 \
  --port 18881
```

SSH 端口转发保持连接时，仍访问 <http://127.0.0.1:18080>。同一端口同时运行一个查看器。
只看训练曲线可另开服务器终端运行 `tensorboard --logdir /home/lwc/projects/wuji-mjlab/logs/rsl_rl/revo3_reorient --host 127.0.0.1 --port 6006`，在本机另建 `ssh -N -p 2219 -L 16006:127.0.0.1:6006 lwc@192.168.201.253` 后打开 <http://127.0.0.1:16006>。

## 当前任务设置

| 项目 | 设置 |
|---|---|
| 机器人 | Revo3 右手，21 个源 URDF 转动关节 / 21 维动作 |
| 物体 | 54 mm 方块，质量 120 g |
| 物理 | 重力开启，手掌固定，方块自由运动 |
| 控制 | 50 Hz；物理步长 0.005 s，每动作 4 个物理步 |
| 策略 | PPO，从头训练，独立实验名 `revo3_reorient` |
| 初始状态 | Revo3 指腹几何拟合并经物理稳定的抓取姿态 |
| 随机化 | 保留小幅位姿噪声、增益和接触等随机化，暂缓大幅质量 / 尺寸扰动 |
| 驱动 / 接触 | 仿真基线增益及碰撞代理，配置在 Revo3 模型目录 |

5000 轮是首轮训练预算，需要结合奖励、存活时长、目标到达次数和实际回放判断是否继续训练。

## 已完成的验证

- 8 项测试通过：checkpoint 刷新容错、21 维执行器顺序 / 限位 / 质量、指尖正运动学以及重力下零动作持块 5 秒。
- GPU 仿真：4 个环境、128 个控制步，动作形状 `[4, 21]`，输出有限。
- PPO：GPU 1 上 **1024 个环境、10 轮训练**成功结束；策略输入 216 维、动作 21 维，价值网络输入 428 维。
- 实时查看器在该短训练中依次加载 `model_0/2/4/6/8.pt`，无加载或仿真错误；最终保存 `model_9.pt`。
- EGL 渲染成功，生成 Revo3 画面及短视频。

上述验证确认训练流程和仿真可以运行，短训练权重尚未学会可靠翻转。

## 本机完整代码与修改入口

本机仓库：`/home/lwc/Documents/Codex/2026-11-30/https-github-com-wuji-technology-wuji/outputs/wuji-mjlab`。
服务器仓库：`/home/lwc/projects/wuji-mjlab`。

- `src/wuji_mjlab/assets/robots/revo3/`：原始 URDF / 网格、生成的 MJCF、指尖资料、仿真驱动和初始姿态。
- `src/wuji_mjlab/tasks/reorient/config/revo3/`：任务配置及 PPO 注册。
- `scripts/convert_revo3.py`：从已随仓库提供的描述文件重建 MJCF。
- `scripts/train/train_rsl_rl.py`：训练入口。
- `scripts/play/watch_training.py`：实时查看与独立回放。

本机副本包含 Git 仓库、Wuji 子模块及已有转笔资源；当前 Revo3 任务使用其独立模型资产。
本机编辑后需要同步修改到服务器；服务器 `braincorl` 以 editable 安装使用该源码。
模型转换与接触代理细节见 [Revo3 模型适配说明](revo3_compatibility_zh.md)。
