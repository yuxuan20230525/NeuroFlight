# 用 Python 扩展 NeuroFlight

[返回 README](../README.md) · [完整示例](../examples/custom_policy.py) · [接口回归测试](../tests/test_sdk.py)

`neuroflight.sdk` 面向本机可信 Python 代码。你可以把自己的策略、奖励和观测指标放在独立脚本中，直接使用项目的 PyBullet DIRECT 动力学。无需先启动浏览器、桌面软件或 FastAPI。

## 从一个可运行的例子开始

在源码根目录使用项目已锁定的 Python 环境。首次开发可执行 `scripts/setup-cpu --python-only`，已有环境可以直接运行示例。

```bash
.venv/bin/python examples/custom_policy.py
.venv/bin/python -m pytest -q tests/test_sdk.py
```

示例从 1.0 m 飞向 1.4 m，输入垂直位置误差和实际垂直速度，输出四路相同的归一化动作。它只演示水平初始姿态下的竖直运动。程序会打印原始回报、自定义回报和高度平均绝对误差。运行示例不会创建训练任务或更改历史实验。

## 编写自己的策略、奖励和指标

```python
import numpy as np
from neuroflight.sdk import Transition, run_episode

def policy(obs):
    # 定高配平。可替换成自己的推理函数。
    return np.zeros(4, dtype=np.float32)

def reward(step: Transition):
    return step.reward - 0.1 * step.info["position_error_m"]

result = run_episode(
    policy,
    seed=42,
    options={"initial_position_m": [0, 0, 1], "target_position_m": [0, 0, 1.4]},
    reward=reward,
    metrics={"height_mae_m": lambda step: abs(step.next_observation[2])},
)
print(result["episode_return"], result["custom_return"], result["metric_means"])
```

每次调用 `run_episode` 都会创建独立环境，随后完成一次重置，运行至真实终止或时限截断。任何回调抛出异常时也会关闭环境。

- `policy(obs)` 接收当前观测副本，返回 4 个位于 `[-1, 1]` 的有限数。每路的 `-1 / 0 / 1` 分别对应零推力、配平推力和最大推力。沿用机型旋翼顺序，禁止把牛顿值直接传给策略动作接口。
- `Transition` 提供动作前后的 `observation` 和 `next_observation`、实际提交的 `action`、环境原始 `reward`、`terminated`、`truncated` 和步后 `info`。其中含 `position_world`、`target_position_m`、`position_error_m`、`actual_thrusts_n` 等遥测。请将回调参数作为只读数据使用。
- `reward` 和 `metrics` 共用同一批真实转移，各自返回有限实数。自定义奖励按回合求和，指标按执行步数取平均。原始回报、结束原因和内置成功判定分别保存在 `episode_return`、`end_reason` 和 `episode_metrics` 中。自定义分数只用于本次离线比较。
- `seed` 控制环境随机数。自定义策略如用到随机数，调用方须另行固定策略种子。比较两组模型时应复用种子、机型、场景和任务配置。

## 直接使用 Gymnasium

```python
from neuroflight.sdk import YAW_PREVIEW, make_env

with make_env(goal_task_v2={"unified": {}}, reference_observation_version=YAW_PREVIEW) as env:
    obs, info = env.reset(seed=42)
    print(env.observation_space, env.action_space)
    print(env.snapshot())
```

`make_env` 和 `run_episode` 可接收相同的环境参数。通过 `vehicle` 和 `scene` 传入配置字典时，使用工作站相同的机型、场景及离地净空校验。省略时使用内置默认配置。以下维度对应表中给出的具体任务。

| 参数 | 维度 | 观测内容 |
|---|---:|---|
| 省略任务或传入 `goal_task={}` | 17 | 目标减当前位置、xyzw 四元数、世界线速度、机体角速度、四路归一化转速 |
| `goal_task_v2={}` | 19 | 在 17 维上追加航向误差的正弦和余弦 |
| `goal_task_v2={"unified": {}}` | 23 | 再追加参考三维速度、参考航向角速度 |
| 统一任务加 `reference_observation_version=POSITION_PREVIEW` | 30 | 再追加参考加速度、参考航向角加速度和前视位移 |
| 统一任务加 `reference_observation_version=YAW_PREVIEW` | 32 | 再追加前视航向相对匀速转向的偏差和航向角速度变化 |

两个前视常量均可从 `neuroflight.sdk` 导入。实际维度以 `env.observation_space` 为准。采用世界系 Z-up、机体系 FLU 和 SI 单位。SDK 返回环境观测，神经网络内部的特征变换应由对应模型完成。加载已有模型时请核对观测契约，尤其注意历史固定悬停任务的相对位置符号与本页默认任务相反。

定点测试用的 `options` 按具体环境的 `reset` 契约校验。上面的两个位置字段适用于 17 维任务。随机轨迹任务请省略固定位置选项。默认机型在每个决策步推进 5 个 4 ms 物理子步，真实失稳可能提前结束。训练或统计时应分别处理 `terminated` 与 `truncated`。

## 通过 Python 管理 PPO 实验

下面的 `start` 会创建真实的后台训练任务，请仅在确实需要训练时执行。

```python
from neuroflight.sdk import PPOExperiments

jobs = PPOExperiments()
run = jobs.start(steps=2048, seed=42, cpu_threads=1, name="开发者 PPO 冒烟")
print(run["id"])
print(jobs.status(run["id"])["status"])
```

- `PPOExperiments()` 按当前项目的实验目录配置打开注册表。也可以传入明确的数据根目录。与桌面或网页端共享记录时，请确保各端使用同一个已挂载的实验目录。
- 默认使用目标条件位置控制。可通过 `goal_task` 或 `goal_task_v2` 提供任务配置，二者互斥。例如 `goal_task_v2={"unified": {}}` 选择统一 Actor。步数、CPU 限制及配置合法性沿用内置管理器校验。
- 使用 `jobs.control(run_id, "pause")`、`"resume"` 或 `"stop"` 请求安全切换。请求返回后通过 `jobs.status(run_id)` 检查实际状态。训练槽被占用时由调度器拒绝新任务。
- SDK 调用与工作站、CLI 共用训练调度、配置冻结和检查点管理。`run_episode` 接收的运行时回调不会自动带入训练。桌面版可通过[开发工作区](development-workspace.md)显式选用可信的奖励和指标扩展，训练和恢复时使用该实验冻结的源码。

若要让新的观测或奖励参与正式训练，应先在独立环境验证，再增加版本化契约、配置校验、快照与恢复测试，最后接入工作站。可参考 [总体架构](architecture.md) 与 [轨迹任务说明](trajectory.md)。
