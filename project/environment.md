# 实验环境记录

安装和自检命令见[实验指南](README.md#1-安装环境)，依赖版本见 [requirements.txt](requirements.txt)。

MuJoCo 实验使用 Windows x64、Python 3.10.22、PyTorch 2.5.1（CUDA 12.1 构建）和 MuJoCo 3.17.0，原实验机器的 GPU 为 NVIDIA GeForce RTX 3060 Laptop GPU。早期玩具模型结果使用 Python 3.8.8 和 PyTorch 1.12.1 的 CPU 环境。

如需查看当前环境是否启用了 CUDA：

```powershell
python -c "import torch, mujoco; print(torch.__version__, torch.cuda.is_available(), mujoco.__version__)"
```
