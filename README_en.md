# Revo3 PPO-RL: Dexterous Hand Adaptation and Training

[中文说明](README.md) · [Revo3 完整命令手册](README_REVO3.md)

This project extends Wuji-MJLab to the **21-DoF Revo3 right hand**, with
PPO training and simulation playback for in-hand cube reorientation.
It builds on **mjlab / MuJoCo Warp + RSL-RL PPO**, adds Revo3 robot and task
configuration, and retains the original Wuji Hand and PenSpin components.

## Revo3 trained policy demo

[![Revo3 in-hand cube reorientation: trained policy simulation](docs/assets/revo3-trained-effect.gif)](docs/assets/revo3-trained-effect.mp4)

**[Play / download the full video (MP4, 30 seconds, 1280×720)](docs/assets/revo3-trained-effect.mp4)**

The looping preview shows `Revo3_Reorient` inference from `model_19999.pt`
with `play=True` and no gradient updates. The floating cube indicates the
target orientation; the cube in the palm is the simulated object.
[Recording metadata and checkpoint hash](docs/assets/revo3-trained-effect.json).

## Pretrained checkpoint and configuration

The checkpoint used in the demo is included in the repository:
[model_19999.pt](pretrained/revo3_reorient/model_19999.pt) (about 11 MB),
along with the original [agent, environment, and viewer configuration](pretrained/revo3_reorient/params).
See the [playback/resume guide](pretrained/revo3_reorient/README.md) and
[SHA256 checksums](pretrained/revo3_reorient/SHA256SUMS).

After installing dependencies, run from the repository root:

```bash
pixi run python scripts/play/watch_training.py \
  --task Revo3_Reorient \
  --run-dir pretrained/revo3_reorient \
  --host 127.0.0.1 --port 18881 --num-envs 1 --device cuda:0
```

Open `http://127.0.0.1:18881` to view the saved policy.

## Revo3 contributions

- Robot adaptation: URDF and meshes, MJCF conversion, 21-dimensional joint
  action mapping, simulation actuators, and initial grasp configuration.
- Task adaptation: Revo3 environment, observation/action configuration, and
  PPO settings built on the upstream cube-reorientation framework.
- Training tools: multiple GPUs, checkpoint resumption, atomic saving, and
  checkpoint retention.
- Visualization: live browser viewer, trained-policy playback, and video recording.

## What is included

- **Wuji Hand cube reorientation** for Wuji Hand 1 and Wuji Hand 2.
- **Wuji Hand 2 PenSpin** reference-motion tracking and deployment.
- **Revo3 Reorient**: a 21-DoF right hand, 50 Hz control loop, and PPO setup
  for in-hand cube pose reorientation.
- MuJoCo/mjlab task configuration, reward and curriculum code, checkpoint
  helpers, ONNX export utilities, browser training viewer, and deployment
  bridges.
- Robot descriptions, meshes, textures, scene files, tests, and task-specific
  documentation. The Wuji robot descriptions are kept in the
  `wuji-description` Git submodule.

The repository is derived from
[wuji-technology/wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab),
with the Revo3 model, task configuration, training helpers, and Chinese
operating notes added in this working copy.

## Requirements

For the standard training environments:

- Linux x86_64
- NVIDIA GPU with a CUDA 12.8-capable driver
- Python 3.11+
- [pixi](https://pixi.sh) 0.72 or newer

The supported installation path for the original Wuji Hand and PenSpin tasks
is pixi. Revo3 has additionally been verified in the existing `braincorl`
Conda environment; see the Revo3 guide when using that environment.

## Installation

```bash
# Install pixi once, if needed.
curl -fsSL https://pixi.sh/install.sh | bash
export PATH="$HOME/.pixi/bin:$PATH"

# Clone this repository and its robot-description submodule.
git clone --recurse-submodules https://github.com/lc-agent/-PPO-RL.git
cd -- -PPO-RL
git submodule update --init --recursive

# Resolve the training and playback environment.
pixi install

# Verify task registration.
pixi run list-envs
```

`pixi install` creates the `default` training/playback environment. The
deployment environments are available as `reorient-deploy` and
`pen-spin-deploy` when their hardware and vendor SDK dependencies are needed.

## Quick start

List registered tasks:

```bash
pixi run list-envs
```

Train a task (append task-specific overrides after `--` as described by the
task documentation):

```bash
pixi run train --task WujiHand_Reorient
```

Play a saved rsl-rl checkpoint:

```bash
pixi run play --task WujiHand_Reorient --checkpoint-file path/to/model.pt
```

Export a checkpoint to ONNX:

```bash
pixi run export-onnx path/to/model.pt
```

The exact task name and required asset bundle depend on the hand generation.
Use the task guides below before starting a hardware run.

## Revo3: train, resume, and replay

The Revo3 task is registered as `Revo3_Reorient`. The repository includes the
Revo3 robot description, MJCF conversion script, environment/PPO configuration,
checkpoint retention helpers, live browser viewer, and convenience scripts.

```bash
# List the Revo3 task.
python scripts/list_envs.py

# Start a new run in an already prepared braincorl environment.
python scripts/train/train_rsl_rl.py \
  --task Revo3_Reorient \
  --gpu-ids "[0]" \
  --agent.logger tensorboard \
  --agent.upload-model False \
  --live-viewer True \
  --live-port 18881 \
  env.scene.num_envs=1024 \
  agent.max_iterations=5000 \
  agent.save_interval=100 \
  agent.checkpoint_keep_last=1 \
  agent.run_name=revo3_reorient

# Continue from the latest Revo3 checkpoint.
REVO3_GPU_IDS="[0]" bash scripts/train/resume_revo3_latest.sh

# Replay the newest checkpoint in the browser viewer.
REVO3_PLAY_GPU=0 bash scripts/play/play_revo3_latest.sh
```

For the full server setup, GPU selection, SSH port forwarding, TensorBoard,
video recording, checkpoint inspection, and source synchronization commands,
see [README_REVO3.md](README_REVO3.md). The task-specific implementation and
model adaptation notes are in [docs/revo3_training_zh.md](docs/revo3_training_zh.md)
and [docs/revo3_compatibility_zh.md](docs/revo3_compatibility_zh.md).

The shell launchers above require the original server-local
`local/braincorl/activate.sh`; the two-GPU launcher also requires its
local NCCL library. These files are not distributed. On a fresh clone,
use the Python entry points in your prepared environment and adjust GPU IDs.
Revo3 ONNX metadata and real-hand drivers still require adaptation.

## Task documentation

| Task | Supported robot | Setup | Training | Deployment |
|---|---|---|---|---|
| [Cube Reorient](src/wuji_mjlab/tasks/reorient/README.md) | Wuji Hand 1 / Wuji Hand 2 | [setup](src/wuji_mjlab/tasks/reorient/docs/setup.md) | [train](src/wuji_mjlab/tasks/reorient/docs/train.md) | [deploy](src/wuji_mjlab/tasks/reorient/docs/deploy.md) |
| [PenSpin](src/wuji_mjlab/tasks/pen_spin/README.md) | Wuji Hand 2 | [setup](src/wuji_mjlab/tasks/pen_spin/docs/setup.md) | [train](src/wuji_mjlab/tasks/pen_spin/docs/train.md) | [deploy](src/wuji_mjlab/tasks/pen_spin/docs/deploy.md) |
| [Revo3 Reorient](src/wuji_mjlab/tasks/reorient/config/revo3) | Revo3 right hand | [compatibility notes](docs/revo3_compatibility_zh.md) | [training notes](docs/revo3_training_zh.md) | [full operating guide](README_REVO3.md) |

The release asset bundle for the original Wuji tasks contains hardware models,
task checkpoints, motion clips, recipes, and shared hand jigs. The Revo3 demo
checkpoint and matching configuration are included under
`pretrained/revo3_reorient/`; demo media is included under `docs/assets/`.
Other training outputs, local environments, and recordings remain ignored
by Git. Obtain the original Wuji task models and motion clips separately as
described in the task guides.

## Repository layout

```text
src/wuji_mjlab/                 Python package, assets, tasks, and robot models
src/wuji_mjlab/tasks/reorient/ Cube reorientation and Revo3 configurations
src/wuji_mjlab/tasks/pen_spin/ PenSpin task and deployment assets
deploy/                         Hardware-facing deployment packages
pretrained/revo3_reorient/      Published checkpoint, configuration, and checksums
scripts/train/                  PPO training and resume entry points
scripts/play/                   Checkpoint playback and live viewer tools
scripts/convert_revo3.py       Rebuild Revo3 MJCF from the checked-in source
tests/                          Project-level regression tests
docs/                           Project and Revo3 operating notes
```

## Verification

Run the fast project test suite in the prepared environment:

```bash
pixi run python -m pytest -m 'not slow'
```

Run formatting/lint checks when changing Python code:

```bash
pixi run ruff check src scripts deploy tests
```

GPU simulation, live viewing, and physical-hand deployment require the
corresponding CUDA, camera, SDK, and hardware setup. A passing unit test does
not replace a hardware safety check.

## License and attribution

The project is released under the Apache License 2.0. See [LICENSE](LICENSE)
and [NOTICE](NOTICE) for the complete terms and third-party attribution.

If you use the original Wuji-MJLab components, please also preserve their
upstream attribution and citation information in [CHANGELOG.md](CHANGELOG.md).
