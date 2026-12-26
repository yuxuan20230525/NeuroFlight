# NeuroFlight

**面向四旋翼强化学习研究的三维仿真工作站** · Ubuntu 24.04 x86_64 · Apache-2.0

[下载桌面版](https://github.com/yuxuan20230525/NeuroFlight/releases/latest) · [开发者接口](docs/developers.md) · [实验与命令行手册](docs/experiments.md) · [架构](docs/architecture.md) · [开发路线](ROADMAP.md)

NeuroFlight 将真实 PyBullet 物理状态呈现在三维视图中，支持 PPO 训练、实验归档、检查点恢复和确定性复测。可在桌面、浏览器或独立 Python 脚本中使用。所有动作仅用于隔离仿真，不连接飞行器，不修改飞控固件。

## 开始使用桌面软件

1. 下载发行页中以 `_amd64.deb` 结尾的安装包，用 Ubuntu 应用中心安装。软件包含 CPU 版 PyTorch、Python、训练依赖和已构建的前端。系统包管理器负责 GTK 和 WebKitGTK 等桌面库。
2. 在应用菜单打开 **NeuroFlight**。程序自行启动后台服务，重复打开会激活已有窗口。
3. 进入 **工作台 → 新建训练**，选择 PPO 与位置和航向任务，或选择统一 Actor 训练悬停和轨迹跟踪。第一次可填写 8,192 步，只验证流程。核对参数后点击 **开始训练**。
4. 在 **训练中心** 暂停、停止、恢复或查看曲线。在 **实验管理** 选择兼容检查点派生新实验。关闭软件会释放本次预览，已经开始的训练独立继续。关机前请手动暂停并等待检查点保存。
5. 在 **三维仿真** 启动预览，选择机型、模型和航线，使用冻结测试重复相同种子。初次安装无模型时可先运行配平仿真。
6. 左下角 **设置** 或 `Ctrl+,` 可调整外观、打开页面、快捷键、仿真画质、PPO 默认参数、系统通知、数据与诊断和软件更新。偏好只作用于后续操作，历史实验读取原快照。

**SAC 待完善**。桌面和网页仅提供 PPO 训练入口，SAC 历史数据可查，原有 CLI 和后端接口保留兼容。依赖特定悬停检查点的 30 维迁移方案需要本地来源。无历史数据时可从 23 维统一 Actor 起步，再从兼容检查点扩展至 30、32 维。

### 数据与更新

桌面首次启动优先检查 `/mnt/neuroflight-data`。已绑定的数据盘缺失时会提示重试，避免误建空库。无该挂载目录的新设备使用 `~/.local/share/neuroflight/data`。实验与检查点不随软件卸载而删除。支持以绝对路径环境变量 `NEUROFLIGHT_DATA_DIR` 指定测试数据目录。源码版和桌面版如需共享历史记录，应指向同一本地数据根目录。

软件默认每天向 GitHub Releases 检查一次稳定版本，可关闭。手动下载更新后验证签名及 SHA-256，运行训练期间延后安装。请勿加载不可信的模型或运行来源不明的扩展脚本。

## 自己编写代码

开发环境使用项目目录内固定版本的工具链。仅开发 Python 接口时，运行以下命令。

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

自定义 Python 函数在调用者进程内运行。内置训练进程不执行外部上传的脚本。要把新奖励用于正式训练，请按[扩展指南](docs/developers.md)增加版本化配置与恢复测试。

## 浏览器与完整源码开发

```bash
./scripts/setup-cpu
export PATH="$PWD/.local/node/bin:$PATH"
npm --prefix frontend test
npm --prefix frontend run build
.venv/bin/neuroflight workbench --profile x500
```

打开 [本机工作站](http://127.0.0.1:8765)。桌面版不需要上述命令。贡献代码前请阅读[贡献指南](CONTRIBUTING.md)、[安全说明](SECURITY.md)和[第三方声明](NOTICE)。原始研究记录与完整 CLI 说明见[实验手册](docs/experiments.md)。
