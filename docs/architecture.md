# NeuroFlight 总体架构

NeuroFlight 使用 PyBullet 作为虚拟四旋翼的物理状态来源。工作站的预览与正式 PPO/SAC 训练分别持有仿真实例，核心训练和评估可由命令行独立运行。PX4 SITL、Gazebo 和 ROS 2 运行于独立的只读验证环境。 [开发路线图](../ROADMAP.md)

## 桌面、浏览器与开发接口

1.1 版在相同的仿真与训练接口之上提供两个独立入口。浏览器连接工作站，桌面程序启动本机专属服务并注入开发工具。环境层持有参考观测、任务默认配置和单步数据契约。使用 SDK 运行单个 DIRECT 环境时，无需加载训练引擎或 HTTP 服务。详见[模块边界与扩展](adr/0004-workstation-modules.md)。

## 目录与依赖方向

```text
NeuroFlight/
├── README.md
├── ROADMAP.md
├── configs/                       # 项目默认配置和本机数据目录
├── containers/sitl/                # 隔离 SITL 镜像与只读遥测烟测
├── docs/                          # 环境报告、架构和 ADR
├── scripts/                       # 锁定环境安装和基线测试
├── src/neuroflight/
│   ├── desktop/                    # 桌面会话、项目编辑和 PTY
│   ├── sdk/                        # 仿真接口与按需加载的训练客户端
│   ├── model_export/               # 独立导出、生成 C++、离线数值对照
│   ├── sitl/                       # 可选的隔离 SITL 只读回放
│   ├── envs/                       # Gymnasium 悬停任务及契约
│   ├── configuration.py            # 版本化机型、场景校验和配置修订
│   ├── training/                   # PPO/SAC、调度、SQLite、检查点和评估
│   ├── workbench/                  # 独立预览、FastAPI 控制与只读状态流
│   └── sim/pybullet/               # 仿真生命周期、机型和旋翼模型
│       └── profiles/               # 内置 X500 与合成 Generic YAML
├── frontend/                      # React / TypeScript / Three.js 界面
├── desktop/                       # Tauri 窗口与后台进程生命周期
└── tests/                         # 环境及仿真自动化测试
```

- 仿真模块持有独立的 PyBullet 客户端。物理内核接收四路虚拟推力并产生状态快照。无界面测试与本机查看器复用模型、积分和状态接口。
- Goal 2A 的 Gymnasium 环境负责策略动作转换、观测顺序、任务奖励和回合生命周期。训练、评估及其测试可在不运行桌面、Node、FastAPI、Gazebo、ROS 2 或 Docker 的 CPU 环境执行。 [Gymnasium 环境接口](https://gymnasium.farama.org/api/env/)
- 工作站由独立进程推进预览，FastAPI 推送最新真实快照，React 通过 Three.js 绘制状态。独立训练进程通过 SQLite 读取控制请求并发布指标，FastAPI 和 CLI 共享训练任务接口。 [训练与工作台进程边界](adr/0002-training-workbench-boundary.md)
- PX4 SITL 依赖固定的独立容器。遥测采集接口使用 ROS 2 和 XRCE，通过离线记录与 Python 项目交换数据。坐标转换和回放将于 Goal 7 实现。 [SITL 兼容性与验证](compatibility.md)

## Goal 1 物理与状态契约

- 默认 `x500` 使用 `4 ms` 固定物理时间步与 `9.8 m/s²` 重力。每步接受四个有限、合法的虚拟旋翼目标推力，单位为 N，顺序为 YAML 中的旋翼索引。配置中的上下限定义该机型支持的范围。
- 机体系为 FLU，实验世界坐标系为 `Z-up`，姿态四元数采用 `xyzw`。位置单位为 m，线速度为 m/s，角速度和旋翼转速为 rad/s。
- 动力学先将目标推力换算为目标转速，再在每个固定物理步更新各虚拟旋翼的一阶转速状态。物理力和偏航反扭矩由当步的旋翼转速得到，快照中的旋翼速度来自同一状态。X500 合并基座和四个旋翼的质量与惯量，使用五个基座碰撞盒。 [X500 参数来源与近似](adr/0001-x500-provenance.md)
- `Snapshot` 包含机型标识 `profile`、仿真时间 `time_s`、步数 `step`、世界质心位置 `position_world`、姿态 `orientation_xyzw`、世界线速度 `linear_velocity_world`、机体角速度 `angular_velocity_body`、四路模型旋翼速度 `rotor_speeds_rad_s` 和地面接触状态 `ground_contact`。采样对象供命令行验收、查看器和后续预览进程使用。

## Goal 2A Gymnasium 契约

PPO 归一化动作使用四维 `Box[-1, 1]`，每个通道的 `-1`、`0`、`1` 分别对应零推力、该机型悬停推力和最大旋翼推力。任务目标为世界坐标 `(0, 0, 1)` m，每次策略决策执行五个物理子步，回合时限为 250 次决策。

| 观测顺序 | 维数 | 含义 |
| --- | ---: | --- |
| 位置误差 | 3 | 世界坐标下相对悬停目标的误差 |
| 姿态 | 4 | `xyzw` 四元数 |
| 世界线速度 | 3 | 世界坐标下的线速度 |
| 机体角速度 | 3 | FLU 中的角速度 |
| 归一化旋翼速度 | 4 | 按旋翼索引记录的速度与各自上限的比值 |

环境在 `reset(seed=...)` 初始化随机数状态，`step(action)` 分别报告自然终止和时限截断。训练和独立评估记录各自的种子。训练清单与模型一起保存配置和契约版本，评估用新建的 `DIRECT` 环境验证模型可加载、采样可执行且指标可记录。

## 目标条件 PPO

`GoalConditionedEnv` 复用固定目标环境的四路指令映射、动力学和终止边界。新观测契约 `goal-hover-obs-v1` 的前三维采用世界坐标 `target - current`。其余为 `xyzw` 姿态四元数、世界系线速度、FLU 机体系角速度和四路实际归一化旋翼转速。位置和速度使用 SI 原值，归一化旋翼转速除以冻结机型的转速上限。机型、场景、归一化、奖励、课程、回合时限和依赖随配置哈希一起保存。

物理子步仍为 4 ms，每次策略决策使用五个子步，控制频率为 50 Hz。500 个决策对应 10 秒。固定目标旧检查点沿用 `hover-obs-v1` 和 250 步时限。PPO 的 256 步采样批次跨回合，环境时限使用 `truncated`，真实碰撞、越界或过倾使用 `terminated`。SB3 仅对时限截断估计终止观测的后续价值。 [Gymnasium 时限语义](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) · [SB3 PPO 采样源码](https://stable-baselines3.readthedocs.io/en/v2.9.2/_modules/stable_baselines3/common/on_policy_algorithm.html#OnPolicyAlgorithm.collect_rollouts)

每次重置分别派生目标和初始状态的随机流。课程只根据训练回合更新，阶段上限为三。检查点保存当前课程阶段和统计窗口，恢复后的下一回合使用独立派生种子。A–E 评估用固定初始位置和目标，以及按种子扰动的姿态和速度；同一次评估使用独立的 PyBullet 实例和固定模型。 [实现与验收报告](goal-conditioned-ppo.md)

## Goal 2B 实时快照

单独的预览进程以 250 Hz 推进虚拟四旋翼。它将最新采样写入一个固定长度的进程间槽位，槽位忙时跳过本次写入。FastAPI 从槽位读取，`/api/preview/stream` 每客户端最多推送 20 次每秒。客户端确认当前序号后接收下一份最新快照。发送、读取变慢或断连时，物理进程不等待界面。

快照携带会话标识、递增的物理步号和仿真时间。Three.js 在浏览器绘制帧中使用最近一份核验后的真实状态，连接断开时标记状态过期。训练进程使用自己的仿真实例和实验目录。

## Goal 3 配置与预览生命周期

- 机型描述 FLU 机体系下的聚合质量和惯量、四路旋翼和固定碰撞模板。场景描述 Z-up 世界中的重力、初始位姿、平面地面和预览模式。两者均采用 SI 单位、Schema 版本和参数来源。规范化后计算 SHA-256，保存到 `configurations/<类型>/<标识>/<修订号>.yaml`。
- 旋翼与碰撞盒的位置相对机体原点。初始世界位置代表质心，姿态按横滚、俯仰、偏航以弧度输入。推力系数单位为 `N/(rad/s)²`，反扭矩系数单位为 `N·m/N`。场景的演示模式用于预览。训练按实验保存悬停目标，默认世界坐标 `(0, 0, 1)` m。
- 机型与场景组合时求解合力和三轴力矩平衡，逐路检查推力裕度，并按当前初始姿态计算各碰撞盒的离地高度。训练归一化动作零点使用各旋翼的配平推力。机型模板可随 Schema 版本扩展为其他几何来源。
- `/api/config` 管理独立配置和修订，`/api/preview/session` 查询生效配置与会话版本。HTTP 生命周期命令携带该版本，过期命令返回冲突。新预览发布首个有效快照后接替旧进程。重置从零步开始，暂停中重置保持暂停。

## Goal 4 实验记录与恢复

- 一项手动实验对应一个后台 worker 和一套不可变数据。用户级 Linux 文件锁覆盖正式命令、工作站和 Goal 2 训练。工作站关闭后 worker 继续执行，启动新的工作站可读取同一实验盘的状态。 [Python 文件锁](https://docs.python.org/3.11/library/fcntl.html)
- 单个 CPU `DIRECT` 仿真实例使用 PPO 或 SAC。启动 worker 时设置逻辑 CPU 亲和性和数值库线程上限。SQLite WAL 保存目标步数、指标、资源采样、检查点索引及恢复段。训练模型、回放和日志放在独立实验目录。 [SQLite WAL](https://www.sqlite.org/wal.html)
- PPO 在完整采样与更新后提交检查点，SAC 在采样和对应更新后提交并保存回放环、目标评论器和熵调节状态。写入同一文件系统的暂存目录、同步数据并原子发布后才更新索引。损坏的版本保留诊断记录，恢复选择最近有效检查点并为新仿真回合派生种子。 [SB3 保存格式](https://stable-baselines3.readthedocs.io/en/v2.9.2/guide/save_format.html)
- 已完成实验可按原目标续训，也可迁移控制策略到新目标。新目标实验先保存第 0 步检查点和来源信息，再开始采样。SAC 迁移实验从空回放开始，用迁移策略预热，128 步后执行优化。已暂停的迁移实验使用自己的回放与更新状态恢复。

## 运行隔离与存储

- 默认项目配置为 CPU、PyBullet 和关闭真实硬件模式。SITL 由独立入口显式启动，局限于私有网络命名空间，零物理设备映射。现有 PX4 固件和工作树作为外部输入。
- 数据目录依次取 `NEUROFLIGHT_DATA_DIR`、本机 `configs/local.toml` 和 `configs/default.toml`。默认使用项目内的 `runs/`，当前主机配置为 `/mnt/neuroflight-data`。运行 `./scripts/check-data-dir` 检查目标挂载和普通用户写权限。
- 容量预算取决于检查点大小、留存数量、遥测录制速率及暂存空间。Goal 4 保存检查点字节数和内存峰值，Goal 7 用十分钟回放样本估算每小时增长。 [主机环境和容量](environment.md)
