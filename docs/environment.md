# 主机环境与容量

2026-11-28 在当前 Ubuntu 工作站执行只读检查。容量估算用于安排实验，首轮训练和录包会补充峰值与增长速率实测。

| 项目 | 检查结果 |
|---|---|
| Linux | Ubuntu 24.04.5 LTS x86_64，内核 `7.0.0-44-generic`。 |
| CPU 与内存 | Intel Core i9-14900HX，24 核 32 线程，15 GiB RAM。检查时 11 GiB 可用，4 GiB 交换空间未使用。 |
| NVIDIA | GeForce RTX 5060 Laptop GPU，PCI ID `10de:2d59`。内核找不到 `nvidia` 模块，`nvidia-smi` 无法通信。 |
| CUDA | `/usr/local/cuda-13.2/bin/nvcc` 报告 Toolkit `13.2.51`。首轮使用 CPU。 |
| Python | 系统 Python `3.12.3`、pip `24.0`、SQLite `3.45.1`。独立训练环境按项目锁文件安装。 |
| 原生仿真 | Gazebo Harmonic `gz-sim 8.15.0`，自带 `empty.sdf` 通过 `gz sdf -k`。现有 PX4 源码描述为 `v1.17.0-dev`，提交 `3e99bd0b3a9f6b617a5993b44ce970f7e5f18bab`，已有原生 SITL 构建。 |
| 容器和 ROS | 主机未检测到 Docker、Podman 或已安装的 ROS CLI。容器镜像版本和运行验证记录见[兼容性报告](compatibility.md)。 |
| 系统盘 | Ubuntu 根分区 ext4。项目创建前约 67 GiB 可用。 |
| 实验盘 | ZHITAI TiPlus7100s 上新增 100 GiB ext4，`/mnt/neuroflight-data` 约 93 GiB 可用。按 UUID 配置自动挂载，当前用户读写通过。 |

主机核对命令包括 `uname -srmo`、`lscpu`、`free -h`、`lspci -nnk`、`nvidia-smi`、`modinfo nvidia`、`df -hT` 和 `findmnt`。容器内的 ROS 2、Gazebo 与 PX4 版本由[镜像配置](../containers/sitl/)固定。 [NVIDIA PCI 设备表](https://download.nvidia.com/XFree86/Linux-x86_64/595.71.05/README/supportedchips.html)

## 本机验收记录

- `scripts/setup-cpu` 从项目锁文件安装 37 个 Python 包和 20 个 npm 包。`scripts/smoke-cpu` 通过离线锁一致性检查、5 项 Python 测试及 React/Vite/TypeScript 临时构建。Python 测试覆盖 PyTorch CPU 与 NumPy、PyBullet `DIRECT`、PPO/SAC 冒烟训练和续训、FastAPI 请求及 SQLite 读写。独立 Python 的 SQLite 为 `3.54.1`。
- `scripts/check-data-dir` 验证数据盘已挂载，并以当前用户执行临时文件的写入、读回和清理。另验证了环境变量覆盖本机配置。
- **2026-11-30 Goal 4 实测**。实验盘当时有 92.9 GiB 可用。PPO 以 2 个逻辑 CPU 完成 2,048 步，峰值 RSS 365.6 MiB，四份检查点共 307.4 KiB。SAC 以 1 个逻辑 CPU 和默认 10 万条容量完成 1,024 步，峰值 RSS 368.0 MiB，两份检查点共 506.5 KiB。短跑时 SAC 回放尚未填满。 [启动命令](../README.md#正式训练与恢复)

## 后续容量

| 阶段 | 累计磁盘预算 | 运行内存预算 |
|---|---|---|
| Goal 0 | 10–20 GiB，包含约 10 GiB 的独立 SITL 镜像与构建余量 | 单实例无界面 SITL 预留 2–4 GiB |
| Goal 1–3 | 20–40 GiB，包含少量多种子实验 | 单环境 CPU 训练预留 2–3 GiB，4 个并行环境预留 4–6 GiB |
| Goal 4–5 及批量对照 | 100–200 GiB，取决于检查点数量和录制时长 | 训练与一个 SITL 并行预留 6–10 GiB，另计桌面程序 |

Goal 4 的 SAC 使用 17 维 `float32` 观测、4 维动作和两个结束标志。缓冲区完整写入时，默认 10 万条约 15.6 MiB，上限 100 万条约 156.4 MiB，另计模型与清单。20 次实验各保留 3 份上限容量的检查点，回放数据约占 9.2 GiB。正式训练记录检查点字节数和进程峰值 RSS，以便按实测调整留存。遥测若以 1 MiB/s 录制，每小时约增加 3.5 GiB，实际增长将在 Goal 7 用十分钟录包验证。 [SB3 回放缓冲区](https://github.com/DLR-RM/stable-baselines3/blob/v2.9.2/stable_baselines3/common/buffers.py#L198-L229)
