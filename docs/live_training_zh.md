# 边训练边查看

训练进程负责更新策略，Viser 查看器用一个独立仿真环境展示最近保存的策略。
页面会自动刷新模型，也可在 Checkpoints 标签中选择历史模型。
取消“自动跟随最新模型”即可固定在选中的阶段。

![实时训练查看器](assets/live-training.jpg)

图为 40 轮短训练的功能验证，展示刷新与播放能力，策略尚未收敛。

## 服务器启动

```bash
source /home/lwc/projects/wuji-mjlab/local/braincorl/activate.sh
python scripts/train/train_rsl_rl.py --task WujiHand2_Reorient_50Hz \
  --gpu-ids "[1]" --agent.logger tensorboard --agent.upload-model False \
  --live-viewer True --live-port 8080 \
  env.scene.num_envs=1024 agent.max_iterations=2000 agent.save_interval=10
```

先通过 `nvidia-smi` 选择空闲 GPU；上面的 1 是示例物理卡号。
本机另开终端建立转发：

```bash
ssh -N -p 2219 -L 8080:127.0.0.1:8080 lwc@192.168.201.253
```

浏览器打开 <http://127.0.0.1:8080>。默认监听服务器的回环地址。
`--live-port` 指定服务器端口，SSH 转发的右侧端口也要对应修改。
查看器与训练共享选中的 GPU，默认每 2 秒检查新模型，文件稳定 1 秒后尝试加载。
图像中的策略每保存一个模型更新一次，以上例子为每 10 轮；`agent.save_interval=1` 可逐轮保存并查看。

新任务首次编译内核可能需要数分钟。页面会先显示初始化状态。
训练启动后，终端会打印运行目录；该目录中的 `viewer.log` 记录查看器输出，
`viewer-status.json` 记录当前模型、更新历史和仿真错误。
训练结束或被中断时，自动启动的查看器会一同关闭。

## 单独查看训练完成后的模型

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/play/watch_training.py \
  --run-dir logs/rsl_rl/wuji_reorient_hand2/你的运行目录 --port 8080
```

启用实时查看的训练会保存实际环境和网络配置，单独查看时自动恢复。
对修改前已有的训练目录，需指定 `--task WujiHand2_Reorient_50Hz`；
旧转笔目录还需 `--recipe` 指向训练时相同的 JSON 配方。
对没有配置快照的旧目录，自定义环境设置需由调用者匹配；网络配置从 `params/agent.yaml` 读取。

转笔训练同样支持 `--live-viewer True`，同时传入：

```text
--task WujiHand2_PenSpin
env.commands.motion.recipe_path=src/wuji_mjlab/tasks/pen_spin/data/recipe/03_continuous_multi_axis.json
```

## 训练曲线

```bash
tensorboard --logdir logs/rsl_rl --host 127.0.0.1 --port 6006
```

另建 SSH 转发 `-L 6006:127.0.0.1:6006` 后打开 <http://127.0.0.1:6006>，查看奖励和损失曲线。

## 本机代码

本目录包含完整 Git 仓库、`wuji-description` 子模块、40 条转笔轨迹与 5 份配方。
主要新增入口为 `scripts/play/watch_training.py`，训练启动选项位于 `scripts/train/train_rsl_rl.py`。
本机编辑后同步对应源码到服务器即可；服务器的 `braincorl` 以 editable 方式引用源码。
Conda 环境和 CUDA 二进制依赖位于服务器，本机这份目录用于查看和编辑代码。
