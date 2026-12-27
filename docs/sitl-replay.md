# 在隔离的 PX4 SITL 中核对四路推理输出

[模型导出与验证](model-export.md) · [桌面版](desktop.md) · [回放实现](../src/neuroflight/sitl/__init__.py)

需要检查导出的 C++ Actor 在 PX4 SITL 编译环境中能否复现 Python 输出时，可启用这项可选验证。只做训练、导出或本机 C++ 对照时，可以跳过此步骤。

回放从文件读取 PyBullet DIRECT 的观测，逐条比对四路归一化虚拟推力。它只运行独立的 POSIX SITL 回放命令，不运行默认飞行启动脚本，不打开串口或发布执行器指令。通过对照只能说明这批输入的推理结果一致，无法证明闭环跟踪精度、跨仿真器动力学一致性或实机适用性。

## 一次性配置

在 NeuroFlight 源码根目录执行。需要 Linux、`rsync`、CMake、Ninja、系统 C++17 编译器和适用于所选 PX4 版本的 SITL 构建依赖。准备可信的完整 PX4 源码，包含已初始化的子模块、`.git` 目录和 `boards/px4/sitl/default.px4board`。请为独立副本和构建另留磁盘空间。

```bash
# 换成本机已具备 SITL 构建依赖的 Python 环境及完整源码路径
PATH="/path/to/px4-venv/bin:$PATH" \
  ./scripts/setup-sitl-verify /path/to/PX4-Autopilot
```

[准备脚本](../scripts/setup-sitl-verify) 默认在 `~/.local/share/neuroflight/sitl-verify` 中创建以下内容。请使用独立的空目录，放在原始 PX4 源码树之外，仅允许受信任的本机用户写入。

- `px4/` 保存源码副本，复制时排除原仓库根目录的构建和文档目录。原工作区保持不变。
- `external/src/` 保存[只读回放模块](../src/neuroflight/sitl/templates/src/neuroflight/replay.cpp)。首次构建在同级的 `external/cpp/` 放入仅返回失败的占位实现。正式验证时由本机导出器生成推理代码和权重。
- `build/` 保存独立的 `px4_sitl_default` 发布构建。选择不同的 PX4 版本时请新建验证目录。

如需更换路径，在运行脚本及启动工作站或 CLI **前**设置相同的 `NEUROFLIGHT_SITL_VERIFY` 绝对路径。通过应用菜单启动时，桌面进程可能无法读取终端里的临时环境变量，建议优先使用默认目录。运行验证时仍需能找到 `ninja` 和 `/usr/bin/c++`。

## 运行和复查

1. 在 PPO 实验详情展开「导出模型与配置 · PX4 推理验证」，选择已发布检查点，点击「核对四路输出」。也可使用[命令行导出](model-export.md#开发用法)的 `--verify` 选项。
2. 本机 C++ 对照通过后，验证进程锁定独立工程，将本次生成的 `neuroflight_actor.hpp`、`neuroflight_actor.cpp` 和 `model_parameters.hpp` 写入 `external/cpp/` 并增量编译。导出 ZIP 中的 `sitl/src/` 对应工程的 `external/src/`，包内的 `cpp/` 对应 `external/cpp/`。回放不接受外部上传的 ZIP 或源码。
3. 临时目录内的 SITL 实例 73 读取 `observations.bin` 和 `expected_actions.bin`。两者为无文件头、小端 float32 数据。每行观测的维数取自检查点契约，每行参考动作有四个分量。比对结束后实例退出。
4. 分别查看本机和 SITL 的结果。至少 1,000 组样本、文件长度匹配、全部误差有限且四路最大绝对误差不超过 `1e-5` 才能通过。工作站可点击「保存对照报告」。CLI 在新建的开发包中写入 `verification.json`，其中 `passed` 对应本机检查，`sitl.status` 对应独立回放。

| SITL 状态 | 后续操作 |
|---|---|
| 未配置 | 检查验证目录中是否有 `build/build.ninja` 和 `external/src/neuroflight/replay.cpp`。 |
| 未执行 | 先检查本机 C++ 对照结果及失败样本。 |
| 未通过 | 若已有验证正在进行，等其结束后重试。编译失败时查阅验证目录的 `last-build.log`，回放异常时查阅 `last-replay.log`。 |
| 通过 | 保存报告和对应开发包，使用 `manifest.json` 的模型与配置哈希、`test_vectors/index.json` 的种子和样本区间复核。 |

验证目录会保留最近复制的模型参数和日志。日志可能随下一次操作刷新，请在复核时另存报告，并记录使用的 PX4 提交。

## 已验证的例子

在 PX4 提交 `42a130f954771c92d3c1675620f3e76d61637b4a` 的独立副本上，32 维统一 Actor 的 1,296 组观测全部通过。Python 与本机 C++、Python 与 SITL 的最大绝对误差均约为 `7.45 × 10⁻⁷`。该结果对应一次确定性输出对照，其他版本和模型需分别验证。
