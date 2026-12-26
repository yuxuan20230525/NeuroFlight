# 实验与命令行手册

[返回项目首页](../README.md) · [开发者接口](developers.md)

以下保留各研究阶段的 CLI 参数、评分口径和复现实验。运行示例前请先进入源码根目录。文中的实验编号与检查点是历史样例，公开发行版不附带这些模型。SAC 只保留历史接口说明，本版桌面训练使用 PPO。

## 统一 Actor 多任务 PPO（开发版）

[架构、任务配比与验收](adr/0003-unified-actor.md) · [最小配置](../configs/unified-actor.json)

工作站的「训练 → 新建训练 → 统一 Actor · 悬停与长距离高速飞行 PPO」使用一个 23 维输入、四路推力输出的可训练 Actor。可以设置 A、B、C 的任务配比、速度档、末段门槛和奖励权重。训练监控分列同档窗口内各类任务的配置占比、成功数、实际样本数和成功率。跟踪与穿越显示各自的参考速度上限，实际回合时限随航线变化。课程窗口随检查点恢复，换档时清空。下方近期指标仅统计本次启动或恢复后结束的回合。独立评估将悬停与恢复任务、穿越途中六项和穿越末段稳定分开。静止回合不计入途中精度分母。仿真预览关闭探索与补偿，显示实际回合时限、航向和空间门进度。

普通 23 维新建任务从随机权重开始。方案 B 会在终局选优、独立留出复验和来源归档后单独准备。可先执行以下无训练诊断。

```bash
.venv/bin/python scripts/check-unified.py --routes 100 --seed 42
.venv/bin/python scripts/check-course-windows.py --trials 1000 --seed 42
.venv/bin/python -m pytest tests/test_unified_actor.py -q
```

### 30 维预判 PPO

在工作站的「训练 → 新建训练」选择「统一 Actor · 30 维预判控制 PPO」。命令行等效入口如下。

```bash
.venv/bin/neuroflight experiment start --algo ppo --reference-preview --steps 256000000 --seed 42
```

新任务从 `20261214T113824Z-ppo-ca9e80f6bf` 的 42,393,600 步悬停检查点迁移 Actor，使用相同的机型和场景。从第 0 步在 A1 开始，Critic 和优化器重新初始化。观测在原 23 维基础上加入三轴参考加速度、参考航向角加速度及 0.30 秒前视参考位移。这些输入由规划航线生成。训练采用 PyBullet `DIRECT` 和单任务锁。

训练详情显示冻结的观测契约和来源。暂停及恢复沿用本任务的检查点。仿真页选择「轨迹跟踪」后可加载该实验，独立评估可使用 `scripts/precision-review.py <实验编号> --latest`。

已有 23 维统一 Actor 轨迹实验也可以派生 30 维训练。派生时保留 Actor、Critic 和探索参数，为两个首层的七个新增输入补零。优化器和课程统计从头开始，默认进 A1。以下命令使用已验证的轨迹检查点作为起点。

```bash
.venv/bin/neuroflight experiment fork 20261221T102512Z-ppo-2df9792a92 \
  --checkpoint 00000002-000055021568 --steps 256000000 --seed 42 \
  --changes configs/reference-preview-fork.json
```

#### 从 30 维检查点修复高速跟踪

已验证的 30 维统一 Actor 可通过 [独立派生配置](../configs/reference-recovery-fork.json) 选择一次性初始化。仅在来源任务已退出且训练槽空闲时执行。下例会创建独立短训。

```bash
.venv/bin/neuroflight experiment fork 20261222T062454Z-ppo-5151597120 \
  --checkpoint 00000003-000168054784 --inherit-course --steps 65536 --seed 42 \
  --changes configs/reference-recovery-fork.json
```

`reference-columns-v1` 在发布子实验零步检查点前初始化 Actor 首层的水平参考速度、水平加速度和航向角加速度共五列。它使用机体水平航向坐标系中的速度差、冻结前视时间、重力和原网络的倾角响应。航向角加速度列使用经仿真筛查的 0.12 s 系数。其余参数按权重派生规则继承，优化器和课程窗口重新开始。所有列继续参与学习，推理时只运行统一 Actor。静止参考的五列输入为零。普通 Fork 和 Resume 不会重复初始化。配方记录在 `fork.json` 和零步检查点中，训练详情的「管理 → Fork 来源」显示版本。

该配置把 C 阶段拆成 11 档，首档普通轨迹和穿越上限分别为 0.78 和 1.131 m/s。新第 4、11 档对应旧 C1、C2，穿越上限分别为 1.2325 和 1.5225 m/s。跨实验比较时对齐种子、任务、初态、航线和实际速度上限。每档仍须满足最近 100 个已结束训练回合成功率严格大于 90% 和各分组门槛。用 `scripts/gear-review.py` 看当前档，用 `scripts/precision-review.py --latest` 看每阶段最高档。两者都需传入实验编号。

#### 从 30 维派生 32 维航向前视 PPO

[航向前视派生配置](../configs/yaw-preview-fork.json) 仅用于已验证的 30 维统一 Actor 权重派生。下例会占用训练槽并创建新实验，有运行中的正式任务时请勿重复执行。

```bash
.venv/bin/neuroflight experiment fork 20261225T043729Z-ppo-c01e89483e \
  --checkpoint 00000001-000051998720 --inherit-course --steps 32768 --seed 42 \
  --changes configs/yaw-preview-fork.json
```

`planned-reference-yaw-v2` 完整保留前 30 维和 0.30 s 位置前视。令 ψ 表示计划航向，ω 表示计划航向角速度，T 为冻结的 0.20 s。第 31 维为 wrap(ψ(t+T) − ψ(t)) − Tω(t)，单位 rad。第 32 维为 ω(t+T) − ω(t)，单位 rad/s。固定航向和恒定转向速率时这两项为零。仅查询已知计划，航线末端按停稳参考取值。训练、独立评估和工作站共用同一环境。未提供未来指令的实时遥控模式尚未验证。

`yaw-preview-columns-v1` 在零步检查点前把 Actor 原有航向角加速度列缩放至 0.20 倍，用原航向误差正弦列的 0.50 倍、参考航向角速度列的 0.32 倍初始化新增两列。系数来自短程仿真对照，全部权重继续学习。Critic 新列补零，优化器和统计窗口重新开始，恢复时不重复初始化。运行时保持单 Actor、无外部补偿。旧契约及新建 30 维入口保持原样。

这份配置的 C 阶段保留原第 5 至第 11 档。界面中 C1 对应原 C5，普通上限 0.88 m/s，穿越上限 1.276 m/s。C7 仍为 1.5225 m/s 穿越上限。验收、奖励和任务比例保持不变。跨实验按相同种子、任务、实际速度、初态和航线比较，不按档位编号直接比较。

#### 按机型推力余量安排航线速度

新建统一 Actor 任务使用 `yaw-envelope-v1`。原有的冻结任务按原配置重放，恢复训练保持原时序。要给已有的 32 维轨迹模型使用新机制，可在训练槽空闲时派生一个独立实验。以下示例使用本轮同速上限对照的来源参数，已启动的训练无需重开。

```bash
.venv/bin/neuroflight experiment fork 20261226T013216Z-ppo-75a3d1c6c6 \
  --checkpoint 00000001-000002920448 --inherit-course --steps 32768 --seed 42 \
  --changes configs/dynamic-route-fork.json
```

[本轮派生配置](../configs/dynamic-route-fork.json) 从原 C3 速度上限开始，保留原 C3 至 C7 五档。模型采用同一组权重，重新建立优化器和课程窗口。其他需要沿用原档位的派生，只需指定 `{"goal_task_v2":{"unified":{"timing":"yaw-envelope-v1"}}}`。旧版的 `trajectory` 由后端重新生成。

- 由质心、惯量、旋翼位置、反扭矩系数、推力上限及场景重力推导双向偏航余量。每个参考采样点按合推力需求重新估算余量，使用其中 80%，同时受用户的角加速度上限约束。航向角加加速度限值为配平角加速度限值除以 max(0.10 s, 4 × 最慢电机时间常数)。这些是离线规划的工程假设，尚未严格求解滚转、俯仰耦合和电机瞬态下的可达域。
- 切向模式保留三维航线、切线方向及停车位置，在急弯前局部调速。按控制周期复核速度、加速度、加加速度、计划航向和转向速率的差分。独立航向按可用余量限制转向时长下界，固定航向保持恒定。无法满足约束时明确报错，不换种子、不裁剪误差、不推迟开始计分。
- 在工作站「创建时配置」查看机型限值。按回合对照参考速度上限、计划均速（含途中停车）、计划峰值和计划航向角加速度峰值。跨版本对照须报告实际均速及航线用时。由于重定时会改变回合长度，单看累计回报无法判断控制精度。
- 轨迹在回合开始前生成，训练、评估与预览共用同一生成器。仿真中无运行时推力补偿，控制仍由统一 Actor 完成。

### 本轮选优后的自动训练

来源实验 `20261216T140347Z-ppo-6e758a28ba` 停在 249,417,472 步。读取交接进度请在项目根目录运行以下命令。

```bash
.venv/bin/python -B scripts/unified-handoff.py
```

原每小时任务检查 `review_complete`。选优和留出复验结束后，按[交接配置](../configs/unified-handoff.json)调用[一次性交接程序](../scripts/unified-handoff.py)。程序校验来源和档案，依次完成恢复测试、离线示范、方案 B 蒸馏、三组等预算短训、起步专项和能力复验。任何一项不通过都保留诊断。无需在新建页另外开训。

本次交接按版本保留结果。命令输出中的 `handoff` 对应首版，`repair` 对应[蒸馏稳定性修复](../configs/unified-distillation-v2.json)，`update` 对应[学习率对照](../configs/unified-update-v3.json)。查看最新已登记版本的阶段及同名 `_alive` 字段。前三版的 `blocked` 记录保留了真实失败。请勿删除状态或重复派发。

第三版在同一机型、任务、种子和预算下，只将三组的 PPO 学习率从 `3e-4` 改为 `3e-6`。每组复用各自上一版第零步权重。该设置仅适用于本轮交接，普通新建训练保持原默认值。来源实验的 `precision-review/unified-handoff-v3/` 下可核对 `*-updates.json` 的近似 KL 与裁剪比例、`*-trial.json` 的闭环结果和 `protection.json` 的能力复验。各文件在对应环节完成后发布。各组分别统计跑满、末段稳定和全过程通过。三组比较以短训末端为准，中途最佳点只供诊断。

第四版用 `response` 和 `response_alive` 展示进度。[纠偏与转向试验](../configs/unified-response-v4.json)仅改变 B 的离线初始化和拟合，训练时仍使用全可训练的单一 Actor。复用已核验的第三版 A、C 同预算对照。可在 `precision-review/unified-handoff-v4/` 查看 `lineage.json`、`distillation.json`、`B-response.json`、`comparison.json` 及 `protection.json`。文件随步骤陆续发布，`pilot-B.json` 只代表短训，正式实验另有 `formal-B.json` 登记。

正式实验使用通过检查的 B 组短训末端 Actor，以种子 42 从 A 阶段最低速度档、第 0 步开始 256,000,000 步 PPO。工作站「创建时配置」区分原教师和实际载入的学生检查点。恢复读取本实验自身的检查点。详情见[技术决策](adr/0003-unified-actor.md#本轮自动交接)。

交接完成后用顶层 `formal` 查看正式实验的实时状态、训练步数与进程身份。`response_alive` 只代表交接进程，`launch_phase` 保留启动时刻的记录。已经登记正式实验后，交接命令只读返回，不会重复派发。

### 统一 Actor 同档诊断

在项目根目录执行 `.venv/bin/python -B scripts/gear-review.py <实验编号>`。脚本从只读注册表选择最新有效检查点和第零步，在最新检查点的课程阶段和速度档上，用同一批固定种子、任务及初态串行运行 PyBullet DIRECT。使用确定性动作，关闭补偿，训练进程无需启动。结果保存在实验的 `precision-review/gear/`，重复执行复用通过完整性检查的记录。配置不符或缺少原始第零步时停止，不用其他权重替代。

工作站的训练详情显示最近发布的同档诊断，列出两个检查点的联合通过数、由失败转为成功和新增失败的样本数。途中统计只计位置转移、三维跟踪和高速穿越，移动段未完成计失败，未取得完整窗口的误差不按零计算。航向分组只覆盖三维跟踪与高速穿越。最高档全阶段验收与同档诊断分开存放，同档结果不进入最佳模型排名。近期训练指标取带探索的最近回合，课程窗口按同阶段同档单独统计。

HTTP 默认值由 `GET /api/training/unified/defaults` 提供。将响应的 `draft` 作为 `goal_task_v2`，连同 `example_error_m` 提交至 `POST /api/training/unified/preview` 进行校验和单步预览。训练仍用 `POST /api/training/runs`，只提交任务草稿及运行参数，不发送示例误差。命令行沿用 `experiment start --algo ppo --goal-task-v2 configs/unified-actor.json --steps N --seed 42`，N 为 256 的正整数倍。每次启动都会占用本机单一训练槽。

已有统一 Actor 实验可用 `experiment evaluate 实验编号 --course A B C --checkpoint 检查点编号 --seeds 种子列表` 独立评估。默认按阶段最高档分层抽样。正式评估固定 100 个种子并另做独立留出验证。若需复测旧 23 维严格航线，向 `--trajectory` 传入仅含 `baseline_task` 的 JSON，其值为旧实验完整冻结的 `goal_task_v2`。这只替换评估环境，保留统一 Actor 输出，原航线和混合任务分表报告。

## 随机轨迹与动态航向 PPO

工作站「新建训练」选择「随机轨迹与动态航向 PPO」可使用三维随机换向课程。A、B、C 都有左右换向和升降，各阶段高度振幅默认分别为 0.10、0.20、0.35 m。全新训练没有可冻结的旧模型。迁移时在旧的精度 PPO 详情中使用 Fork，选中轨迹任务及「升级为三维随机换向 · 途中六项验收与奖惩」，填写已验证的来源检查点。新策略保留前 22 维，追加参考航向角速度。原有 19、22 维任务仍可按冻结配置恢复。

**新任务采用途中六项验收。** 移动段的三维位置 RMSE、P95、峰值分别不得超过 5、10、20 cm，11 个定时航点各自误差不得超过 10 cm，航向 RMSE 和绝对峰值分别不得超过 3°、10°。还须正常完成 7,500 步，且末尾 1 秒连续满足原有五项悬停条件。课程根据综合成功推进。

移动中，位置与航向联合加分每步最多 0.05 分，每个航点最多加减 0.5 分。v4 将位置、航向误差分别按各自的 RMSE 门槛归一化后逐步扣分。位置误差达到 5 cm 时扣 0.02 分，航向误差达到 3° 时扣 0.06 分。两项独立计算，误差翻倍时对应扣分变为四倍，单步分别最多扣 0.32、0.96 分。原有位置长尾和两项峰值扣分继续生效。早到分和持续悬停分只在综合成功时结算。新建或派生时可以修改六项门槛和七项奖惩，创建后冻结。工作站可查看各项得分和未通过原因。详见[计分与复核方法](trajectory-v2-design.md#途中与终点分别计分)。

工作站在带探索的训练窗口和关闭探索的独立复核中，分别列出固定、切向和独立航向的成功数。相同种子和配置的相邻复核出现回报升高、成功数下降时会提示。比较检查点时优先看综合成功数和各航向的表现。不同计分版本的总回报不能直接比较。

正式派生样例使用 [trajectory-aligned.json](../configs/trajectory-aligned.json)。[v3 六项验收](../configs/trajectory-strict.json)可以在 Fork 时勾选「启用 v4 位置与航向均方扣分」保留原航线和门槛。历史[三维换向样例](../configs/trajectory-weave.json)仍按原门槛和计分恢复。同为 23 维时，继承策略、价值网络和冻结悬停权重，优化器和步数重新开始，课程默认从 A 开始。旧版 [等高配置](../configs/trajectory-v2.json) 仅保留用于历史复现。以下命令会新建训练并占用单任务槽，已有任务在运行时无需执行。

```bash
.venv/bin/neuroflight experiment fork 20261216T113335Z-ppo-100b727b00 \
  --checkpoint 00000001-000000221184 --trajectory configs/trajectory-aligned.json \
  --steps 256000000 --seed 42 --data-dir /mnt/neuroflight-data
```

在「仿真 → 轨迹跟踪」选择随机轨迹实验可查看冻结检查点在独立实例中的表现。随机模式保持补偿关闭。可设置当前阶段的预览高度振幅和每段时长，三个阶段的移动时间同步调整。点击「恢复原航线」回到实验的冻结设置。遥测并列显示参考高度、实际高度与参考垂直速度。仿真中途不热切换权重，重新选择模型可加载最新有效检查点。虚拟摇杆诊断只从文件加载 23 维模型并在 DIRECT 中运行，无设备接入。

```bash
.venv/bin/python scripts/virtual-position-review.py \
  /mnt/neuroflight-data/experiments/20261215T151045Z-ppo-d06abde3c0 00000001-000000057344
```

[新版本计算口径、课程与限制](trajectory-v2-design.md)

## 连续轨迹跟踪 PPO

从「仿真 → 轨迹跟踪」查看参考航线、实时飞行轨迹和途中误差。可直接选择已评估的悬停模型作为基线。要保留悬停能力作为训练起点，在训练详情打开「从检查点创建新实验（Fork）」并勾选「派生连续轨迹跟踪任务」。从零训练请在「新建训练」选择「连续轨迹跟踪 PPO」。

默认配置每回合 30 秒，追加三维参考速度。可选 19 维对照组和 150 秒折返配置。途中经过规定位置、跟踪精度达标、跑满时长并在终点稳定悬停才计成功。新旧实验分别保存。查看[命令行、判定规则与对照实验](trajectory.md)、[常规航线](../configs/trajectory-ppo.json)和[长时折返](../configs/trajectory-long.json)。

在支持引导点的历史轨迹模板中勾选「速度补偿」可让模型跟踪独立引导点。引导点标记显示策略输入，参考点和原航线继续用于计分。预览只在当前会话生效。新建和 Fork 轨迹任务可单独设置补偿，旧实验保留原配置。参阅[使用说明与复测](trajectory.md#速度补偿与同步计分)和[显式启用的配置样例](../configs/trajectory-guided.json)。

## 精度 PPO v2

新建 PPO v2 默认使用 64×32 隐藏层、五项连续精度反馈和接近目标时收缩的探索噪声。沿用 19 维观测、四路虚拟推力、50 Hz 控制和 500 步回合。严格成功继续要求末段连续 1 秒同时满足五项范围。工作站将关闭探索的独立评估与带探索的训练窗口分开展示。详见 [精度方案与复核方法](precision-ppo.md)。

以下启动命令会创建一条新实验。已有实验运行时只需查看状态或执行评估。

```bash
.venv/bin/neuroflight experiment start --algo ppo --goal-task-v2 configs/precision-ppo.json --seed 42 --steps 256000000 --cpu-threads 2 --checkpoint-interval 4096
.venv/bin/neuroflight experiment status "$run_id"
.venv/bin/neuroflight experiment evaluate "$run_id" --course A B C --seeds 581001 581002
```

## 位置与航向控制 v2

在「训练 → 新建训练」选择「位置与航向控制 v2」。PPO 和 SAC 都可使用该任务。策略接收 19 维观测，其中前 17 维沿用目标条件位置控制，包含四路转速比值，末尾两维为最短航向误差的正弦与余弦。

创建任务时可修改回合时限、末段保持时间及全部成功门槛。默认要求正常完成 500 步，末段连续 1 秒满足 0.010 m 的位置误差上限、0.010 m/s 的线速度上限、0.5° 的倾角和航向误差上限，以及 0.001 rad/s 的角速度范数上限。训练详情和评估报告均显示实际冻结值。位置、航向和初始速度共用 A → B → C 课程。默认以当前档最近 100 个已结束训练回合为窗口。90/100 保持，91/100 在下一回合升一档并清空窗口。精度 PPO 在 B 内先后使用 ±45°、±60°、±90°，在 C 内使用 ±120°、±150°、±180°，跨主阶段时同步切换位置和初速。课程门槛和窗口在新建或派生时设置。

精度 PPO 航向奖励权重默认 0.2，常规 SAC v2 默认 0.02，A、B、C 的初始速度范数、水平速度和垂直速度上限分别默认为 0.02、0.06、0.35 m/s。工作站可在创建时编辑，也可以用命令行读取下述 JSON 文件。示例使用 100 步回合以便验证接口。

```json
{
  "max_episode_steps": 100,
  "yaw_weight": 0.2,
  "curriculum": {"window_episodes": 100, "success_threshold": 0.9}
}
```

```bash
.venv/bin/neuroflight experiment start --algo ppo --steps 1024 --goal-task-v2 /path/to/task-v2.json
.venv/bin/neuroflight experiment evaluate "$run_id" --seeds 1001 1002
.venv/bin/neuroflight experiment fork "$run_id" --checkpoint "$checkpoint_id" --steps 1024 --seed 43
```

训练详情的「创建时配置」显示冻结的任务、算法、模型、课程、奖励、成功门槛以及创建时名称、分类和系列。当前阶段的成功数与窗口进度单独显示。回合指标分别展示联合达标、位置和航向单项达标、末段精度及任务成功。评估使用冻结回合时限和成功条件，将固定种子上的 8 个航向、多个来向和 C 阶段速度带组合起来，并按速度档汇总。

工作站可重命名、分类、加入系列及筛选实验。已退出的实验可移入回收站或从回收站还原。永久删除须确认实验编号，有子实验的父实验只能软删除。「派生实验」对应 `experiment fork`，按所选检查点复制兼容权重并重新初始化优化器和步数。SAC 同时重置熵调节和回放。使用 `--fresh` 创建新权重，使用 `--changes 文件.json` 覆盖部分冻结配置。派生实验默认从 A 阶段与空窗口开始。要从 B 阶段开始，可将 `{"goal_task_v2":{"curriculum":{"initial_stage":"B"}}}` 保存到变更文件并传给 `--changes`。`--inherit-course` 使用来源检查点的当前阶段，同时指定时两者必须一致。「恢复训练」继续同一实验的算法、阶段和窗口。历史 v2 实验仍按原累计步数课程恢复和评估，可通过派生启用统一课程。历史实验的三个阶段一致时可显式继承该阶段。 [架构与验收说明](position-yaw-v2.md)

## PPO 稳定到达评分

「训练 → 新建训练 → 奖励与评分」可以逐项设置精度代价上限和灵敏度倍数，预览使用当前草稿。代价上限为 0 时关闭该项精度反馈，保留原基础代价和成功判定。灵敏度倍数须大于 0，越小越敏感。可在「回合成功判定」修改五项阈值和保持时间，调整会同步影响精度代价的尺度。

「训练详情 → 创建时配置 → 奖励与评分」展示五项冻结设置及最近最多 100 个已结束回合的平均扣分。扣分来自实际回报分解，代价是指数映射前的量。新建和 Fork 可修改，恢复训练沿用原配置。

在「训练 → 新建训练」选择 PPO 和「位置与航向控制 v2」，打开「奖励与评分」。逐步位置误差权重默认 **1**，早到最高加 **5 分**，持续悬停最高加 **10 分**。修改权重或回合长度时，工作站按后端实际公式刷新上限，并校验连续保持时长是否在回合内。500 步、50 Hz 相当于 10 秒，每步基础分上限为 1，整回合未折扣回报上界为 **515 分**。两个加分权重可分别设为 0，以便做单项对照。

位置、线速度、倾角、角速度、动作幅度和动作变化率加权后先求总代价，再计算指数基础分。增加位置误差权重会加重有位置误差时的基础扣分。航向扣分直接从基础分扣除。逐步轨迹里的 `costs` 保存指数映射前的代价贡献，`components` 保存可相加还原实际回报的分解。日常训练保留完整回合历史以及关键决策步，逐步归因研究可显式启用完整记录。 [奖励日志与复盘](reward-data-review.md)

单步观测达标代表该控制间隔通过判定。以 50 Hz 为例，第 101 个决策通过时，该间隔从 2.00 秒开始。若随后连续通过 50 步，首次稳定区间起点为 **2.00 秒**，确认到达时刻为 **3.00 秒**。回合中失稳会清空当前连续计时，已确认的首次到达保留。默认「严格成功后结算」按首次稳定区间起点和末尾仍在延续的稳定区间给分，末段失稳时两项均为零。精度 PPO 可另选「跑满后按达标片段结算」，按首次稳定区间起点和所有达标片段的累计时长给分。两种模式都要求跑满，晋级只看末段连续达标的严格任务成功率。[配置示例](precision-ppo.md#编辑精度奖励)

新建 PPO v2 的 CLI 和工作站使用精度方案。直接调用 API 并自行提供评分时，须同时传递 `"precision": true` 或从默认配置取得完整方案，旧请求只传 scoring 仍使用原评分。CLI 可在 `--goal-task-v2` 配置文件中添加以下字段。训练快照、检查点、恢复和 `experiment evaluate` 共用冻结契约。历史 v2 实验的奖励口径随原检查点保留，可用 Fork 试验新评分。

```json
{
  "scoring": {"position_weight": 1.0, "early_arrival_max": 5.0, "sustained_hover_max": 10.0}
}
```

训练详情显示冻结评分上限，回合历史与曲线显示实际得分及稳定时间。成功率曲线按最近 20 回合绘制，课程晋级单独使用任务设置的窗口。 [评分与验收说明](stable-arrival-scoring.md)

目标航向坐标对照的实验检查点由 `scripts/validate-stable-rewards --target-frame-followup` 读取。该评估命令校验冻结的来源和研究配置，并将同一检查点在两种策略输入下的表现列在报告中。 [配对试验和复现记录](stable-arrival-scoring.md#目标航向坐标与终局加分交叉对照)

通过独立评估的组合可在 `experiment fork --changes 配置.json` 中显式选用。`ppo_training_recipe` 设为 `stable-arrival-undiscounted-v1` 时，派生任务使用目标航向坐标和近目标角速度反馈，并单独按折扣 1 估计终局加分。基础 PPO 折扣仍为 0.99，回合得分仍按上述公式结算。该方案冻结 32 × 32 网络、1,024 步采样和经验证的优化参数，运行详情可以核对。暂停、恢复和评估从同一检查点读取训练方案。 [验收范围及实测效果](stable-arrival-scoring.md#正式独立验收)

```json
{
  "ppo_training_recipe": "stable-arrival-undiscounted-v1",
  "cpu_threads": 1,
  "checkpoint_interval": 32768,
  "goal_task_v2": {
    "max_episode_steps": 500,
    "curriculum": {"max_stage": "A"},
    "scoring": {"position_weight": 1.0, "early_arrival_max": 5.0, "sustained_hover_max": 10.0}
  }
}
```

## 目标条件 PPO

在工作站「训练 → 新建训练」选择「目标条件位置控制 v1」。回合默认 **500 个控制决策（50 Hz，10 秒仿真）**。高级设置可编辑各课程阶段的目标坐标范围、相对目标的起点偏移、到达阈值以及稳定时间。新实验独立冻结这些配置。训练详情分别显示回合上限、PPO 单轮采样步数 `n_steps=256`、批量大小 `64` 和累计目标步数，并按真实回合结束步号显示回报、长度、位置 RMSE、任务成功率、到达时间与尾段误差。

```bash
.venv/bin/neuroflight experiment start --algo ppo --goal-conditioned --steps 16384 --seed 42
run_id='启动命令返回的实验编号'
.venv/bin/neuroflight experiment evaluate "$run_id" --seeds 1001 1002 1003 1004 1005 \
  --output "/mnt/neuroflight-data/${run_id}-heldout.json"
```

用 `--max-episode-steps` 调整回合长度，或用 `--goal-task 文件.json` 提交完整或局部配置。如下所示，每个范围依次填写 X、Y、Z 的下限与上限。三个阶段的配置依序排列，`{}` 使用该阶段的默认值。

```json
{
  "max_episode_steps": 500,
  "stage": 1,
  "max_stage": 2,
  "stages": [
    {
      "target_range_m": [[-0.3, 0.3], [-0.3, 0.3], [0.8, 1.2]],
      "initial_offset_range_m": [[-0.15, 0.15], [-0.15, 0.15], [-0.1, 0.1]]
    },
    {},
    {}
  ],
  "arrival": {"position_m": 0.1, "linear_speed_m_s": 0.1, "tilt_deg": 5, "hold_s": 0.5},
  "curriculum": {"window_episodes": 50, "success_threshold": 0.8}
}
```

默认训练固定在课程第 1 阶段。提高 `max_stage` 可按近期任务成功率升级，最多到第 3 阶段。各阶段也支持配置初始姿态、线速度和角速度扰动。首次达标会记录时间并继续仿真。成功率要求在回合末连续保持目标精度、速度和姿态阈值，尾段位置精度和跑满时限另行统计。

`experiment evaluate` 以冻结权重执行 A–E 固定目标测试。默认从最新有效检查点读取，`--checkpoint 检查点编号` 可确切指定版本。输出包含每个种子的三段位置 RMSE、速度、姿态、推力变化率、到达与终止情况、实际检查点和配置哈希。预留测试目标及其邻域在随机训练时排除。

默认目标条件实验从全新 Actor、Critic 和优化器开始。若要单独比较迁移效果，可运行 `experiment transfer-ppo "$source_id" --steps 16384 --seed 43`，将已完成的固定目标 PPO Actor 转换到新观测契约，从第 0 步采样训练。恢复和续训使用各自实验的课程序列和权重。 [实现与验收报告](goal-conditioned-ppo.md)

## 正式训练与恢复

在项目根目录执行。每条启动命令建立一项实验并返回 `id`。同一 Linux 用户同一时间可运行一项训练，工作站、正式命令和 Goal 2 的 PPO 命令共用这一限制。

```bash
./scripts/setup-cpu --python-only
.venv/bin/neuroflight experiment start --algo ppo --steps 2048 --seed 42 --checkpoint-interval 512 --target-position 0 0 1.4
.venv/bin/neuroflight experiment status
run_id='启动命令返回的实验编号'
.venv/bin/neuroflight experiment status "$run_id"
.venv/bin/neuroflight experiment pause "$run_id"
.venv/bin/neuroflight experiment resume "$run_id"
.venv/bin/neuroflight experiment stop "$run_id"
```

SAC 可使用 `.venv/bin/neuroflight experiment start --algo sac --steps 1024 --buffer-size 100000 --checkpoint-interval 512`。PPO 默认使用两个逻辑 CPU，SAC 默认使用一个。用 `--cpu-threads` 指定 1–4 个逻辑 CPU。PPO 的目标步数和检查点间隔按 256 步设置，SAC 预热 128 步，回放容量须为 64–1,000,000 条。两组示例均可独立验收训练和检查点链路。

固定目标实验可通过原有 CLI 或 HTTP 接口创建，在工作站查看、恢复和评估。CLI 参数 `--target-position X Y Z` 以米为单位，默认 `0 0 1`。上例将目标设为 `1.4 m`，飞机仍按场景的初始位姿开始。新版固定目标 PPO 的回合默认 500 步，现有检查点保存的旧任务继续使用 250 步。固定目标 SAC 的默认回合仍为 250 步，两种算法都可用 `--max-episode-steps` 为新实验指定时限。训练详情显示生效目标，观测、奖励和回合位置均方根误差共用该目标。

通过 `--vehicle <标识>@<修订号>` 和 `--scene <标识>@<修订号>` 选择工作站里已保存的配置。新实验固定原始配置、解析后的碰撞盒、悬停目标、算法设置、依赖和种子。每个实验目录包含 `configuration.json`、`vehicle.yaml`、`scene.yaml`、分段日志和 `checkpoints/`，同一数据根目录下用 `experiments.sqlite3` 索引指标、恢复段和检查点。

暂停或停止会在安全边界提交检查点后结束进程。「恢复训练」和 `experiment resume` 让暂停、停止或中断的实验跑完原定步数。恢复使用已校验的检查点，开启一个独立播种的仿真回合。CPU 百分比以一个逻辑 CPU 为 100%，工作站也显示当前和峰值内存。退出工作站后训练可继续，通过重开工作站或 `experiment status` 查看。

### 从已完成的实验续训

在已完成的实验详情选择「从检查点续训」，填写**新增训练步数**。界面先显示候选检查点与预计累计步数，启动后更新为实际检查点及起始步数。CLI 可先用 `--dry-run` 查看预计值，再提交续训。

```bash
source_id='已完成实验的编号'
.venv/bin/neuroflight experiment continue "$source_id" --additional-steps 256000 --dry-run
.venv/bin/neuroflight experiment continue "$source_id" --additional-steps 256000
```

PPO 的新增步数按 256 步为单位，SAC 接受正整数。续训创建独立实验，继承机型、场景、任务和算法设置，并加载模型与优化器。目标条件 PPO 同时恢复课程阶段和近期成功窗口，SAC 同时恢复熵调节状态及回放。若检查点损坏，程序会尝试较早的检查点，并按实际起点加新增步数计算目标。例如从第 1,024,000 步加载并新增 256,000 步，累计目标是 1,280,000 步。新实验编号可用于 `experiment status`，原实验的配置、曲线和产物仍可查询。

### 用此模型训练新目标

在已完成的实验详情选择「用此模型训练新目标」，填写新坐标和本次训练步数。下面的命令用已完成的 PPO 模型训练新的 `1.4 m` 悬停目标，飞机仍按来源场景的初始位姿开始。

```bash
source_id='已完成实验的编号'
.venv/bin/neuroflight experiment retarget "$source_id" --target-position 0 0 1.4 --steps 512
```

新目标实验从第 0 步开始，使用来源的控制策略权重和新初始化的价值网络与优化器。SAC 从空回放启动，第一步就用迁移来的策略采样，收集完 128 步后开始优化。实验详情显示来源检查点、源步数和新旧目标。候选检查点有损坏时会尝试较早的版本。使用 `experiment status` 或工作站查看新实验，暂停后用 `experiment resume` 恢复它自己的训练状态。

同一个悬停目标下追加训练时，使用「从检查点续训」或 `experiment continue`。续训沿用累计步数和完整训练状态。PPO 两种操作的步数都按 256 步为单位。

## Goal 2 PPO 训练与独立评估

在项目根目录执行。训练使用一个 PyBullet `DIRECT` 实例和 CPU，模型由独立的评估进程重新加载。

```bash
./scripts/setup-cpu --python-only
.venv/bin/neuroflight train --algo ppo --profile x500 --seed 42 --steps 2048
.venv/bin/neuroflight eval --run-dir /实际的运行目录
```

训练命令输出实际采样步数、策略参数变化和运行目录。把 `--run-dir` 替换为输出中的 `run_dir`。训练目录包含 `model.zip` 和 `manifest.json`，评估使用种子 1001–1005，并写入 `evaluation.json`，其中包含每回合的回报、长度、位置均方根误差和结束原因。可使用 `--data-dir` 覆盖实验目录。该预设用于验收采样、更新、保存、加载与评估链路，策略收敛由后续正式实验评估。

## 启动三维工作站

```bash
./scripts/setup-cpu
PATH="$PWD/.local/node/bin:$PATH" npm --prefix frontend run build
.venv/bin/neuroflight workbench --profile x500
```

在本机浏览器访问 [127.0.0.1:8765](http://127.0.0.1:8765)。工作站从单独的 PyBullet 进程接收真实状态，显示世界坐标轴、机体轴和四个旋翼的转速。工具栏可启动、暂停、继续、重置和停止预览。暂停后查看静止姿态，重置会建立新会话并保持暂停。按 `Ctrl+C` 可结束工作站和预览，正在运行的训练可独立继续。需要换端口时使用 `--port`。

### 工作站导航

工作台汇总当前训练、预计剩余时间、最新检查点和系统资源。训练中心默认打开正在运行的任务，实验管理保留历史记录、分类、派生与回收站，模型评估显示关闭探索的结果。参数配置可以独立打开，仍通过仿真会话应用机型及场景。原来的 `#simulation` 和 `#training` 地址可直接访问。

统一 Actor 的课程晋级面板使用已结束回合还原各速度档的进入步数、成功数和累计仿真时长。点击档位查看限速和任务分项。训练监控使用本次运行近期发布的检查点估算剩余时间，缺少足够样本时等待统计。全程及指定区间曲线按需读取，绘图保留区间峰谷。工作站同步显示训练已保存、独立评估和仿真当前加载的检查点。

### 仿真页

[三维仿真 → 轨迹跟踪](http://127.0.0.1:8765/#simulation) 统一提供模型和航线选择。另一个独立入口「配平仿真」用于检查机型与场景。工作站启动时优先尝试已评估的悬停基线。预览在独立 PyBullet DIRECT 进程中加载实验的冻结机型、场景与评分标准，全程关闭探索。切换预览不会启动、暂停或修改训练。

1. **训练模型**按创建时间编号，最早可用项为 `#001`，时间以北京时间显示。列表默认最新在前，点击表头可反向排序。目录跳过回收站和没有有效模型的任务。编号便于浏览，追溯时使用「模型来源」里的原始实验 ID、检查点路径和哈希。
2. **检查点**优先选择「评估最佳」，也可切换至「最新有效」。后端复用训练页选优规则，仅在同一实验内比较完整 A、B、C 各 100 个固定种子回合的关闭探索结果，统一 Actor 必须使用各阶段最高档。先比较最弱阶段和三阶段总成功数，再根据任务和航向等指标排序。未参加完整评估的检查点不能成为最佳。同档诊断不参加排名。「相对最佳」表示该点在已有评估中排名第一，但未通过全部筛选标准。模型更新后需手动加载，当前回合不会热切换权重。
3. **预览航线**中的「最佳模型 · 定点悬停」直接加载历史悬停基线。要测当前统一 Actor 自身的悬停能力，选「定点恢复」。另可选择原地转向、斜向转移、波浪蛇形、立体八字、双层螺旋、中途悬停再起步、原三维随机航线，以及固定、切向、独立航向的高速穿越。按模型和课程显示兼容选项，默认 A 阶段不提供高速穿越。预设仅用于评估，采用原模型的航线时间规划、空间门和判定规则。历史轨迹模型沿用自己的可调参数与观测契约。
4. **冻结测试**可留空使用当前画面中的回合种子，也可填写 0 至 4294967295 的整数。点击后从第零步重新仿真，锁定已加载检查点和种子。回合结束后保留终帧，显示成功判定、终帧误差及适用的途中精度、航向峰值、有效速度和首次峰值超限步号。「原样重跑」或在同一服务中停止再启动会校验并沿用原检查点。原文件损坏或被移除时明确报错。手动暂停与冻结测试独立，暂停中重置仍需点击继续。「解除冻结」恢复逐回合随机采样。
5. **比较权重**时可冻结一次，再在同一实验内切换最佳与最新检查点，保留种子、阶段和预设。不同实验的机型、速度规划或任务配置可能不同，即使种子相同也不能保证逐时刻参考相同。冻结选择仅保存在当前工作站服务中，重启服务后需重新选择。

接口 `GET /api/preview/models` 返回目录、完整评估结果摘要和各阶段可用预设。原有 `POST /api/preview/start` 和 `/api/preview/reset` 仍要求当前 `revision`。例如在轨迹预览中选用已评估模型时提交 `source="trajectory"`、`run_id`、`selection="best"`、`stage="C"`、`preset="overpass"`、`seed=42`。不传种子则逐回合采样。省略轨迹实验的 `selection` 保持旧版 API 的最新有效检查点行为。使用 `reuse_model=true` 时需要匹配当前模型及选择方式。仅提交版本的重置操作自动沿用冻结设置，不接受客户端指定的权重文件路径。

「透视」和「俯视」将起点和参考航线一起取景。「跟随」随着机体平移，仍可手动旋转和缩放。可单独开关世界坐标轴、机体轴和「目标与轨迹」。紫色虚线标记参考航线，蓝色线条显示本回合已收到的轨迹点。悬停目标的圆环仅作定位，不代表误差阈值。地面大格 1 m、小格 0.25 m，H 标记世界原点。外观与地面标线只用于渲染，不增加物理碰撞体。

「实际旋翼转速」来自电机响应后的仿真状态。转速差取同一帧四路最大值减最小值，在显示前计算。桨叶相位按相邻快照的转速、转向和仿真时间差估算，高速时用半透明桨盘表示扫掠范围。不能从画面中数桨叶转过的圈数来推算实际转速。暂停或断流时停止推进桨叶。

没有有效模型时会标明原因，使用「配平仿真」。在「参数设置」里编辑机型和场景，或用 YAML 导入、导出并保存修订。应用草稿并重置会切换到配平仿真。旧场景的 `motion: demo` 仍可读取，工作站已移除固定动作循环。仿真操作不会修改训练进程、模型或实验记录。

### 训练页

[训练 → 新建训练](http://127.0.0.1:8765/#training) 使用独立窗口。精度 PPO 的位置、线速度、倾角、航向和角速度各占一行，同一行可核对达标阈值、代价上限、灵敏度倍数和阈值处代价。新建与派生共用参数编辑和评分预览。代价上限设为 0 只关闭该项惩罚，成功判定仍检查该项。开始训练前可查看后端计算的回合时长、理论回报上界和固定误差扣分示例。

「训练监控」区分带探索的近 20 回合统计、当前课程晋级窗口和关闭探索的独立评估。最近评估与综合最佳分别标出模型步数。通过「创建时配置」「回合数据」「检查点与恢复」「实验管理」查看冻结参数、实际采样、恢复记录和派生选项。

运行 `.venv/bin/python -m pytest -q` 复核物理、环境检查、PPO 保存与评估、WebSocket 慢读与断开场景。使用工作站启动步骤中的 Node 路径运行 `npm --prefix frontend test` 和 `npm --prefix frontend run build`，校验前端、有界状态处理和生产构建。

## 运行 Goal 1 仿真

在项目根目录安装锁定的 Python 环境，再激活项目虚拟环境。

```bash
./scripts/setup-cpu --python-only
source .venv/bin/activate
.venv/bin/python -m pytest -q
neuroflight smoke-physics --profile x500
neuroflight view-env --profile x500
```

- `smoke-physics` 使用 PyBullet `DIRECT`，检查悬停、上升、切断推力后下落及地面接触、单旋翼力矩方向、转速滞后和实例隔离。命令通过退出状态报告结果，适用于无显示器的环境。
- `view-env` 在本机图形会话打开 PyBullet 窗口，用同一套物理模型查看实际仿真过程。窗口默认运行 8 秒，可用 `--seconds` 指定时长。
- 两个命令均接受 `--profile x500` 或 `--profile generic`。X500 的尺寸、质量和旋翼配置源于已固定的 SITL 仿真模型。Generic 提供独立的合成机型，用于验证参数化加载。 [X500 参数来源](adr/0001-x500-provenance.md)

2026-11-30，本机 X500 与 Generic 均通过 `DIRECT` 烟测。X500 窗口显示机体、地面、世界坐标轴及机体坐标轴，执行 2000 个物理子步，共 8.0 仿真秒，机体高度变化 +0.619868 m，窗口正常退出。

## 验证 Goal 0 开发环境

基线为 Ubuntu 24.04 x86_64。设置脚本将固定版本的 Python、uv、Node 和依赖放在项目目录，训练默认使用 CPU。

```bash
cd ~/NeuroFlight
./scripts/setup-cpu
./scripts/smoke-cpu
./scripts/check-data-dir
```

`smoke-cpu` 验证 Torch 与 NumPy 互转、PyBullet `DIRECT`、Gymnasium/SB3、SQLite 和 FastAPI，以及已安装的前端工具链。依赖清单和传递依赖分别固定在 `pyproject.toml`、`uv.lock` 和 `frontend/package-lock.json`。安装与测试输出显示在终端，测试会清理临时产物。若需重建环境，可以移除项目的 `.venv/`、`frontend/node_modules/` 和 `.local/` 中的工具缓存，再运行安装脚本。 [环境与容量报告](environment.md)

实验目录按 `NEUROFLIGHT_DATA_DIR`、本机 `configs/local.toml`、项目 `configs/default.toml` 的顺序选择。本机部署指向 `/mnt/neuroflight-data`，检查会确认挂载和普通用户读写。其他机器默认使用项目下的 `runs/`，也可通过 `NEUROFLIGHT_DATA_DIR=/path/to/experiment-data ./scripts/check-data-dir` 验证外置数据目录。训练试验、配置修订与 SQLite 使用同一块本地数据盘。

## 验证隔离 SITL

SITL 使用锁定的 PX4/Gazebo 镜像和单独的 ROS 2 Jazzy 服务。容器运行于私有内部网络，PX4 遥测经 Micro XRCE-DDS 送到 ROS 2。在具备 Docker Engine 和 Compose v2 的独立 Ubuntu runner 上运行以下命令。日志显示在终端，脚本退出时清理本次容器与网络。 [SITL 配置说明](../containers/sitl/) · [兼容性报告](compatibility.md)

```bash
./containers/sitl/smoke --config-only
./containers/sitl/smoke
```

## 项目资料

| 文档 | 内容 |
|---|---|
| [环境与容量](environment.md) | 主机实测、CPU/GPU 状态、磁盘预算 |
| [版本兼容性](compatibility.md) | PX4、Gazebo、ROS 2 和 DDS 版本及验证状态 |
| [总体架构](architecture.md) | 目录树、依赖方向、动作契约和检查点 |
| [开发路线图](../ROADMAP.md) | Goal 0–9 的交付与自动化验收 |
| [训练与工作台进程边界](adr/0002-training-workbench-boundary.md) | CPU 训练、实时预览和状态传输 |
