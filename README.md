# NeuroFlight

**面向四旋翼强化学习研究的三维仿真工作站** · Ubuntu 24.04 x86_64 · Apache-2.0

[下载桌面版](https://github.com/yuxuan20230525/NeuroFlight/releases/latest) · [开发者接口](docs/developers.md) · [实验与命令行手册](docs/experiments.md) · [架构](docs/architecture.md) · [开发路线](ROADMAP.md)

NeuroFlight 将真实 PyBullet 物理状态呈现在三维视图中，支持 PPO 训练、实验归档、检查点恢复和确定性复测。可在桌面、浏览器或独立 Python 脚本中使用。所有动作仅用于隔离仿真，不连接飞行器，不修改飞控固件。

## 开始使用桌面软件

1. 下载发行页中以 `_amd64.deb` 结尾的安装包，用 Ubuntu 应用中心安装。软件包含 CPU 版 PyTorch、Python、训练依赖和已构建的前端。系统包管理器负责 GTK 和 WebKitGTK 等桌面库。
2. 在应用菜单打开 **NeuroFlight**。首次打开输入本机昵称，以后会显示问候页，按回车可跳过。蓝色粒子在进入工作台后继续移动并响应鼠标，可在 **设置 → 通用 → 粒子光效** 关闭。程序自动启动后台，重复打开会激活已有窗口。
3. 进入 **训练中心 → 新建训练**。1.1 版默认选择 **V7.1 · 32 维**，统一 Actor 在同一任务中学习悬停和轨迹跟踪。第一次建议把总训练步数改为 8,192，仅验证流程。按向导核对网络、任务、奖励和资源后点击 **开始训练**。
4. 在 **训练中心** 暂停、停止、恢复或查看曲线。在 **实验管理** 选择兼容检查点派生新实验。关闭软件会释放本次预览，已经开始的训练独立继续。关机前请手动暂停并等待检查点保存。
5. 在 **三维仿真** 启动预览，选择机型、模型和航线，使用冻结测试重复相同种子。初次安装无模型时可先运行配平仿真。
6. 左下角 **设置** 或 `Ctrl+,` 可调整外观、打开页面、快捷键、仿真画质、PPO 默认参数、系统通知、数据与诊断和软件更新。偏好只作用于后续操作，历史实验读取原快照。

**SAC 待完善**。桌面和网页只提供 PPO 新建入口，SAC 历史数据可查，原有 CLI 和后端接口保留兼容。

### 从零开始或使用已有参数

**新建训练** 从随机权重、第 0 步开始，无需下载旧模型。任务按版本顺序列出并标明观测维数。V7.1 使用航向前视和机型余量调速，默认两层隐藏层为 64 × 32。可在「网络与学习参数」设置 1 到 4 层，每层 1 到 256 个神经元，也可改学习率、每轮采样步数、批大小和更新轮数。注意总步数与检查点间隔必须为每轮采样步数的整数倍，批大小应整除每轮采样步数。默认总步数为 256,000,000，点击开始前可编辑。

在 **训练中心 → 使用已有参数继续训练** 选择来源实验，按需操作。

| 操作 | 适用情形 | 步数和状态 |
|---|---|---|
| 恢复原训练 | 暂停、停止或中断的实验 | 沿用原实验、配置和检查点，完成原计划 |
| 从检查点续训 | 已完成的实验再追加步数 | 建立关联记录，继承完整训练状态，从实际加载步数累加 |
| 派生新实验 | 要更改任务配置或选择不同检查点 | 可继承兼容权重，重新初始化优化器，从第 0 步开始 |

历史模型按创建时的契约加载。不要仅凭观测维数相同判断权重兼容性。V7.1 的 32 维指每次决策输入的观测量个数。

**模型评估** 或 **实验管理** 支持[导出配置、控制策略、续训备份和推理开发包](docs/model-export.md)。可用本机 C++ 对照四路输出，另可配置[隔离 PX4 SITL 回放](docs/sitl-replay.md)。备份包含所选检查点，完整历史曲线仍保存在实验库。

### 数据与更新

桌面首次启动优先检查 `/mnt/neuroflight-data`。已绑定的数据盘缺失时会提示重试，避免误建空库。无该挂载目录的新设备使用 `~/.local/share/neuroflight/data`。实验与检查点不随软件卸载而删除。支持以绝对路径环境变量 `NEUROFLIGHT_DATA_DIR` 指定测试数据目录。源码版和桌面版如需共享历史记录，应指向同一本地数据根目录。

软件默认每天向 GitHub Releases 检查一次稳定版本，可关闭。手动下载更新后验证签名及 SHA-256，运行训练期间延后安装。请勿加载不可信的模型或运行来源不明的扩展脚本。

## 自己编写代码

桌面用户可直接打开 **开发工作区 → 新建示例项目**，打开 `example.py` 并按 `F5`。在编辑器内修改策略，用内置终端查看 PyBullet DIRECT 输出。需要把自定义奖励或指标用于训练时，在项目的 `hooks/` 下编写扩展，再到新建训练的网络与学习参数页选择并确认信任。参见[开发工作区教程](docs/development-workspace.md)。

源码开发使用项目目录内固定的工具链。仅开发 Python 接口时，运行以下命令。

```bash
git clone https://github.com/yuxuan20230525/NeuroFlight.git
cd NeuroFlight
./scripts/setup-cpu --python-only
.venv/bin/python examples/custom_policy.py
.venv/bin/python -m pytest -q tests/test_sdk.py
```

下面的例子只运行一个仿真回合。四个零动作表示各路名义悬停推力。按需替换策略函数，或增加自己的指标与奖励回调。

```python
import numpy as np
from neuroflight.sdk import run_episode

def my_policy(observation):
    return np.zeros(4, dtype=np.float32)

result = run_episode(my_policy, seed=42,
                     metrics={"height_error_m": lambda t: abs(t.next_observation[2])})
print(result["episode_return"], result["metric_means"])
```

| 开发需求 | 接口或源码 |
|---|---|
| 自定义策略、奖励对照、指标 | [run_episode 与 Transition](src/neuroflight/sdk/simulation.py) · [可运行示例](examples/custom_policy.py) |
| 自行控制重置、采样与终止 | [make_env](docs/developers.md)，支持 17、19、23、30、32 维契约 |
| 启动和管理后台 PPO | [PPOExperiments](src/neuroflight/sdk/training.py)，与桌面及 CLI 共用单任务锁 |
| 环境、奖励和轨迹 | [环境代码](src/neuroflight/envs/) · [轨迹说明](docs/trajectory.md) |
| 机型与物理 | [物理引擎](src/neuroflight/sim/pybullet/) · [机型来源](docs/adr/0001-x500-provenance.md) |
| 训练、评估、实验和恢复 | [训练引擎](src/neuroflight/training/) · [训练手册](docs/experiments.md) |
| HTTP、WebSocket 与三维界面 | [本机服务](src/neuroflight/workbench/) · [React 界面](frontend/src/) |
| 桌面程序、打包与发布 | [Tauri](desktop/) · [后台](src/neuroflight/desktop/) · [构建与验收](docs/desktop.md) |

SDK 的离线回调在调用者进程内运行。桌面训练扩展在启动前进行独立预检，代码和 SHA-256 随实验冻结，恢复时复用同一快照。普通网页版不开放本机终端、项目文件编辑或脚本上传。模块边界和回归检查见[技术决策](docs/adr/0004-workstation-modules.md)。

## 浏览器与完整源码开发

```bash
./scripts/setup-cpu
export PATH="$PWD/.local/node/bin:$PATH"
npm --prefix frontend test
npm --prefix frontend run build
.venv/bin/neuroflight workbench --profile x500
```

打开 [本机工作站](http://127.0.0.1:8765)。桌面版不需要上述命令。贡献代码前请阅读[贡献指南](CONTRIBUTING.md)、[安全说明](SECURITY.md)和[第三方声明](NOTICE)。原始研究记录与完整 CLI 说明见[实验手册](docs/experiments.md)。
