# 模型参数导出与四路推理对照

[返回 README](../README.md) · [配置 PX4 SITL 回放](sitl-replay.md) · [导出器测试](../tests/test_model_export.py)

打开 PPO 实验详情，展开「导出模型与配置 · PX4 推理验证」。选择具体检查点，核对步数和编号，然后点击「导出 ZIP」。正在运行的任务也可选取已经完整发布的检查点。导出器只使用指定的检查点，文件损坏时会报告具体错误，请重新选择。

| 类型 | 适用场景 | 主要内容 |
|---|---|---|
| 实验配置 | 核对任务和物理参数 | configuration.json、vehicle.yaml、scene.yaml |
| 仅 Actor 参数 | 开发其他推理程序 | actor_weights.npz、architecture.json、观测和动作契约 |
| 完整续训包 | 备份本次选中的 PPO 状态 | 实验配置和检查点目录，含优化器、种子、进度及适用的课程状态 |
| PX4 推理开发包 | 比较两种推理实现 | Actor 参数、C++ 推理库、SITL 回放模块和确定性测试向量 |

配置及续训备份可能包含自定义扩展源代码，分享前请检查。备份不会打包数据库、曲线、其他检查点或整个软件环境。恢复原实验仍从训练中心操作。可在独立目录解压并检查续训包，当前版本没有整包导入入口，请勿直接覆盖实验库。

## 验证结果如何阅读

点击「核对四路输出」。工作站会在独立进程重建环境、恢复模型并关闭探索。PyBullet DIRECT 产生至少 1,000 组观测，Python 和本机 C++ 接收相同的观测。统一 Actor 额外分配悬停、位置转移、独立航向轨迹和切向穿越任务，固定种子和样本范围见 test_vectors/index.json。

每组四路误差须全部不超过 1e-5，才能计为通过。报告给出通过率、四路各自最大绝对误差、本机 C++ 平均推理时间、Actor 数组字节数和模型 SHA-256。可保存 JSON 报告，失败样本会列出索引和两组输出。

本机对照通过后，若已配置独立的 PX4 SITL 工程，系统另行编译和执行只读回放，并单独报告状态。显示「未配置」时只完成了本机验证。回放不向执行器发布控制指令，推理一致不代表策略已能通过飞行任务或真机验收。

## 开发用法

使用项目虚拟环境或软件自带的 Python。选择一个尚不存在的输出目录，确保其父目录已存在。将以下变量替换为自己的实验编号、检查点编号和输出目录。

```bash
RUN_ID="实验编号"
CHECKPOINT="检查点编号"
OUTPUT="/mnt/neuroflight-data/新开发包目录"
.venv/bin/python -I -m neuroflight.model_export \
  "/mnt/neuroflight-data/experiments/$RUN_ID" \
  "$CHECKPOINT" "$OUTPUT" --verify
```

默认生成 development 包。可用 `--kind actor`、`--kind resume` 或 `--kind config` 单独导出，其中 config 的检查点参数用 `-`。只有 development 包支持 `--verify`，验证需安装 g++。

进入导出包的 cpp 目录即可在 Linux 本机独立运行。

```bash
c++ -std=c++17 -O2 -ffp-contract=off neuroflight_actor.cpp check.cpp -o check
./check < ../test_vectors/observations.bin > actions.bin
```

- 调用 `neuroflight::predict(observation, actions)`，输入和输出长度分别由头文件中的 input_size、output_size 给出。返回 false 时不可消费本次输出。
- 输入是环境原始观测，SI 单位、世界 Z-up、机体 FLU、四元数 xyzw，转速已除以各路上限。具体切片、历史位置误差方向、前视时间和旋翼顺序以导出契约为准。缺少传感器或参考值时不得自行补零。
- 权重使用行优先 float32。以 `numpy.load("actor_weights.npz", allow_pickle=False)` 读取。网络结构、激活和配平处理见 architecture.json 与 C++ 实现。新版统一 Actor 保留机头水平坐标变换和最后一层隐向量配平差。旧双分支检查点保留其原有混合规则。
- 输出为四路归一化虚拟推力命令。观测与参考动作的二进制文件均为小端 float32、无文件头、按样本顺序排列。
- ZIP 中 manifest.json 记录模型、冻结配置和每个导出文件的 SHA-256。仅导出本机已知的 PPO 模型，接口不接受外部模型文件、C++ 源码或任意文件路径。

## 本机 API

使用 `POST /api/models/export` 提交 `run_id`、`checkpoint_id` 和 `kind`，成功时返回 ZIP。使用 `POST /api/models/verify` 只提交前两个字段，返回 JSON 对照报告。桌面端沿用当前会话授权。检查点编号使用目录的末段，不加 checkpoints/ 前缀。
