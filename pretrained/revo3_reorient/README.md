# Revo3 已训练策略与配置

本目录提供首页 30 秒演示视频所用的训练 checkpoint 与原始配置，可用于推理、回放和续训。

| 文件 | 用途 |
|---|---|
| `model_19999.pt` | 原始训练 checkpoint，约 11 MB |
| `params/agent.yaml` | PPO、策略网络、价值网络及训练运行参数 |
| `params/env.yaml` | 训练时导出的环境配置 |
| `params/viewer.pkl` | 浏览器查看器恢复训练环境与网络配置的 cloudpickle 快照 |
| `manifest.json` / `SHA256SUMS` | 来源、文件大小与 SHA256 校验值 |

任务为 `Revo3_Reorient`，源运行目录为 `2026-12-01_01-55-14_revo3_resume`，checkpoint 编号为 19999。本目录不包含 TensorBoard 日志或本机运行环境。使用前按根目录 README 安装训练依赖，并初始化子模块。

## 校验文件

在仓库根目录运行：

```bash
(cd pretrained/revo3_reorient && sha256sum -c SHA256SUMS)
```

## 浏览器回放

```bash
pixi run python scripts/play/watch_training.py \
  --task Revo3_Reorient \
  --run-dir pretrained/revo3_reorient \
  --host 127.0.0.1 --port 18881 \
  --num-envs 1 --device cuda:0
```

打开 `http://127.0.0.1:18881`。查看器使用 `viewer.pkl` 恢复保存的训练配置，因此包含该配置中的噪声与随机化；不会更新策略参数。异机回放需安装兼容的 Python、mjlab、RSL-RL、PyTorch 等依赖，版本参见 `pixi.toml` / `pixi.lock`。pickle/PT 文件仅应从可信来源加载。

## 视频录制

以下使用当前任务的 `play=True` 配置，与首页视频的录制模式一致：

```bash
pixi run python scripts/record_video.py \
  --task Revo3_Reorient \
  --checkpoint-file pretrained/revo3_reorient/model_19999.pt \
  --num-envs 1 --video-length 1500 \
  --video-height 720 --video-width 1280 \
  --camera-distance 0.5 --camera-lookat -0.10 0 0.60 \
  --video-dir videos/revo3_pretrained
```

## 继续训练

在仓库根目录执行（GPU 编号和环境数按本机调整）：

```bash
# 复制到训练入口的恢复目录，保留 pretrained 中的原始文件。
mkdir -p logs/rsl_rl/revo3_reorient/revo3_pretrained
cp -R pretrained/revo3_reorient/. logs/rsl_rl/revo3_reorient/revo3_pretrained/

pixi run python scripts/train/train_rsl_rl.py \
  --task Revo3_Reorient \
  --gpu-ids "[0]" \
  --agent.logger tensorboard \
  --agent.upload-model False \
  --agent.resume True \
  --agent.load-run revo3_pretrained \
  --agent.load-checkpoint model_19999.pt \
  env.scene.num_envs=1024 \
  agent.max_iterations=1000 \
  agent.checkpoint_keep_last=1 \
  agent.run_name=revo3_pretrained_resume
```

`agent.max_iterations=1000` 表示本次追加轮数。新运行会写入 `logs/rsl_rl/revo3_reorient/`，保留本目录中的原始 checkpoint。原始 `agent.yaml` 中的 `max_iterations=12150` 是那次续训运行的追加预算，`load_checkpoint=model_7850.pt` 是那次运行的恢复起点；均为来源记录，不代表本目录 checkpoint 的当前编号。上述续训示例使用当前任务配置，并显式选择这里发布的 `model_19999.pt`。
