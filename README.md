# SuperMimic · 玄盾 B93

31 轴人形机器人动作跟踪，供 MuJoCo 仿真使用。[动作库](data/b93_all_v5/manifest.json)含 13 类、71 段动作，共 24,700 帧，采样率 50 Hz。[随附权重](checkpoints/latest/)保存于第 674,200 步，含优化器状态和课程进度。F07 的末跳转体仍未稳定完成。

## Windows 播放

在仓库根目录执行。已有播放环境时，可将 `B93_PLAY_PYTHON` 设为对应的 Python 可执行文件路径。

```powershell
py -3.10 -m venv .venv-play
.\.venv-play\Scripts\python.exe -m pip install -r requirements-play.txt
.\B93-play.cmd
```

用左右键切换动作，空格暂停，R 重播，L 循环，F5 重载权重。按 1–9、0、F1–F3 切换分类。

指定权重目录和动作编号可单独播放。例如，循环查看随附权重的后空翻。

```powershell
.\B93-play.cmd checkpoints/latest --motion F04 --loop
```

## 训练与续训

训练需要 Ubuntu 或 WSL Ubuntu、Python 3.13 和支持 CUDA 的 NVIDIA 显卡。先在 Linux 环境的仓库根目录执行 `uv sync --locked --no-dev`。训练环境与 Windows 播放环境分开安装。

```bash
bash scripts/b93.sh resume --iterations 20000 --envs 1096
```

在 Windows 上也可以通过 PowerShell 启动 WSL 训练并查看实时画面。

```powershell
.\B93.ps1 resume -Iterations 20000 -Envs 1096 -Gui
```

- `resume` 追加训练步数，恢复网络、优化器和课程进度，重新填充经验池。用 `start` 从头训练。
- 默认播放和续训优先使用 `logs/` 中最近保存的本地权重，没有本地存档时使用随附权重。训练不会覆盖随附权重。
- `-Flips`（Linux 用 `--flips`）在训练全部动作的同时重点练习翻腾。续训如需继续专项练习，应再次传入此选项。显存不足时减小环境数量。
- 在 PowerShell 中用 `.\B93.ps1 status` 查看进度，`.\B93.ps1 view` 打开预览，`.\B93.ps1 stop` 保存并停止。用 `.\.venv-play\Scripts\python.exe scripts/b93_tensorboard.py` 查看曲线。

本仓库基于 [HybridRobotics/SuperMimic](https://github.com/HybridRobotics/supermimic) 修改，适配 B93 模型、本地训练、动作课程和 Windows 播放。[原项目论文](https://arxiv.org/abs/2610.28480)

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
