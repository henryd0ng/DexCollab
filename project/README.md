# DexCollab 实验指南

本目录包含 `test0` 分支的实验代码与产物。[返回分支首页](../README.md)可查看主要结果和报告。

## 1. 安装环境

从仓库根目录执行。记录中的运行环境为 Windows x64、Python 3.10.22、PyTorch 2.5.1 和 MuJoCo 3.17；完整版本见 [requirements.txt](requirements.txt)，PyTorch 使用 CUDA 12.1 构建。

```powershell
cd project
conda create -n handmarl python=3.10 -y
conda activate handmarl
python -m pip install "torch==2.5.1+cu121" --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

如果需要重新导出 MP4，再执行 `python -m pip install "imageio[ffmpeg]==2.38.0"`。

## 2. 快速检查

后续命令都在 `project/` 下运行。第一条检查多智能体环境接口；第二条运行随机动作并核对 Shadow Hand 的 20 个控制维度，渲染可用时会写出 `results/sim/handreach.png` 和 `handreach.gif`。

```powershell
python -m sim.marl_wrapper
python sim/smoke_handreach.py
```

## 3. 复现实验

| 任务 | 命令 | 结果 |
| --- | --- | --- |
| LQ 玩具模型（E1–E5） | `python toy/run_experiments.py --exp all --workers 4` | [results/toy/](results/toy/)：解析解、学习曲线、耦合与通信相图 |
| Shadow Hand 耦合阶梯（L1、L1.5、L2） | `python sim/run_sim_experiments.py --suite all --workers 4` | [results/sim/](results/sim/)：到达、捏合、方块旋转 |
| Shadow Hand 精密合围（LC） | `python sim/run_sim_experiments.py --suite LC --workers 4` | [results/sim/](results/sim/)：合围成功率、误差和通信量 |
| Adroit 机械臂抓取、搬运与投递（LP） | `python sim/run_pick_place.py --mode full --workers 4` | [results/pick_place/](results/pick_place/)：回报、抓起率、投递成功率和终端误差 |

`--suite all` 只包含耦合阶梯，LC 需单独运行。仿真训练脚本会根据已有的 `train_logs.csv` 跳过已完成的配置；要从零复跑又保留本分支的结果，请先在独立副本中移开对应的结果目录。

### 从现有结果生成图表和视频

```powershell
python sim/plot_sim.py
python sim/render_pick_place.py
```

`plot_sim.py` 读取 Shadow Hand 的 CSV；`render_pick_place.py` 读取 LP 日志和检查点，生成对比图与视频。要重新计算 Shadow Hand 的 S3 算力、故障隔离和局部适应性指标，可运行 `python sim/eval_s3.py`。这些脚本会写入对应的结果目录。

## 4. 修改代码从哪里开始

| 路径 | 内容 |
| --- | --- |
| [toy/](toy/) | LQ 模型、解析协调损失，以及改变耦合强度和通信维度的实验 |
| [sim/tasks.py](sim/tasks.py)、[sim/finger_partition.py](sim/finger_partition.py)、[sim/marl_wrapper.py](sim/marl_wrapper.py) | Shadow Hand 任务、手指与手腕控制分组、PettingZoo 环境接口 |
| [sim/pick_place_env.py](sim/pick_place_env.py)、[sim/run_pick_place.py](sim/run_pick_place.py) | Adroit 抓放任务及训练配置 |
| [algos/networks.py](algos/networks.py)、[algos/ppo_trainer.py](algos/ppo_trainer.py) | 集中式基线、异构策略、消息与门控机制、PPO 训练 |
