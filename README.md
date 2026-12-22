# SuperMimic · 玄盾 B93

31 轴人形机器人动作跟踪。训练和 Play 共用 [V5 动作库](data/b93_all_v5/manifest.json)，包含 12 类、64 段、23,247 帧，采样率 50 Hz。随仓库提供第 482,900 步的训练权重、优化器状态和起身课程进度。仅用于仿真。

## Windows 播放

首次使用，在仓库根目录运行以下命令。已有播放环境可通过 `B93_PLAY_PYTHON` 指定 Python 可执行文件。

```powershell
py -3.10 -m venv .venv-play
.\.venv-play\Scripts\python.exe -m pip install -r requirements-play.txt
.\B93-play.cmd
```

左右键切换动作，空格暂停，R 重播，L 循环，F5 重载最新权重。按 1–9、0、F1、F2 切换分类。单独查看三个起身动作和助跑回旋踢可双击 `B93-play-four.cmd`。

## 训练与续训

训练使用 Ubuntu、Python 3.13 和 NVIDIA CUDA。首次安装在 Linux 或 WSL Ubuntu 的仓库根目录执行 `uv sync --locked --no-dev`。训练环境与 Windows 播放环境分开。

```bash
bash scripts/b93.sh resume --iterations 20000 --envs 1096
```

Windows 可用 PowerShell 启动 WSL 训练并查看实时画面。

```powershell
.\B93.ps1 resume -Iterations 20000 -Envs 1096 -Gui
.\B93.ps1 status
.\B93.ps1 stop
```

- `resume` 在已有步数上追加训练，恢复网络、优化器和起身课程。经验池及采样器重新填充。用 `start` 从头训练。
- `-Gui` 开启训练画面，窗口关掉后用 `.\B93.ps1 view` 重新打开。显存不足时减小 `-Envs`。
- 训练记录存入 `logs/`。续训和 Play 优先读取本地最新存档，首次使用时读取 [随附权重](checkpoints/latest/)。训练不会覆盖随附权重。
- 查看本地曲线可运行 `.\.venv-play\Scripts\python.exe scripts/b93_tensorboard.py`。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [train_b93.py](src/supermimic/scripts/train_b93.py) | 校验动作与模型，配置训练 |
| [b93_control.py](src/supermimic/b93_control.py) | 仿真扭矩、刚度与阻尼 |
| [rise_practice.py](src/supermimic/runners/rise_practice.py) | 均衡采样与分阶段起身 |
| [b93_play.py](scripts/b93_play.py) | 实时策略播放与镜头控制 |

本仓库基于 [HybridRobotics/SuperMimic](https://github.com/HybridRobotics/supermimic) 修改，适配 B93 模型、本地训练、动作课程和 Windows 播放。[原项目论文](https://arxiv.org/abs/2610.28480)

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
