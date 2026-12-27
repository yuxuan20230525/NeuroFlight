# Linux 桌面开发与检修

[项目首页](../README.md) · [Python 扩展接口](developers.md) · [实验手册](experiments.md)

## 个性化与开发

首次打开先输入昵称。保存昵称后和以后每次启动，问候页默认保持显示，直到点击「进入工作台」或按回车。若希望约两秒后自动进入，可在 **设置 → 通用** 开启「自动进入工作台」。从 1.1.2 升级时，旧版默认写入的自动进入设置会重置为关闭。昵称仅用于本地显示。进入 **设置 → 通用** 可更改昵称、界面语言、启动问候与光效。蓝色粒子在问候页及各个工作页面持续漂移，移动鼠标时会出现连线和光晕。切换页面时保留运动轨迹，窗口隐藏时暂停绘制。关闭「粒子光效」、使用低功耗画质或开启系统减少动态效果即可停用。

界面支持简体中文、英文和跟随系统，用户内容、源码、日志及部分后端提示会保留原文。

**设置 → 外观与字体** 可独立修改界面字体、正文字号和编辑器字号。侧栏的加减按钮、`Ctrl + 加号`、`Ctrl + 减号`、`Ctrl + 滚轮` 可调整缩放。点击百分比或按 `Ctrl + 0` 恢复 100%。在设置页编辑后点保存。窄窗口下导航移到顶部，可横向滚动。开启记忆窗口后，保存页面可用尺寸，避免反复把标题栏高度加入窗口。

[开发工作区](development-workspace.md)提供项目、代码、终端和扩展接口。[模型导出](model-export.md)支持四类文件及独立核对。桌面安装包包含可选的 `/opt/neuroflight/scripts/setup-sitl-verify`，构建依赖和 PX4 源码须另行准备。

## 组件与流程

Tauri 2 使用系统 WebKitGTK。主窗口由同一用户的单实例插件管理。桌面主程序相对于自身路径找到独立 CPython 和前端，使用匿名管道接收就绪信息并核对软件版本。服务仅绑定动态回环端口。前端只有在本次窗口的源下才获得会话标识。HTTP 使用专用请求头，WebSocket 在握手中校验源和会话。桌面特有操作仅挂在专属服务，普通浏览器服务仍可使用原接口。

Python 后台单独管理预览，桌面打开时不启动 Bullet 预览。退出时关闭管道并回收本次服务和预览。训练进程使用独立会话，持有原有的用户训练锁。重新打开从 SQLite 读取任务与检查点。运行中不升级或卸载软件。

| 用途 | 默认路径 |
| --- | --- |
| 系统安装 | `/opt/neuroflight` |
| 设置、窗口状态、启动日志 | `~/.config/neuroflight` |
| 日志与手动导出的诊断包 | `~/.local/state/neuroflight/logs` |
| 更新缓存 | `~/.cache/neuroflight/updates` |
| 实验与模型 | 优先已挂载的 `/mnt/neuroflight-data`，全新安装无挂载目录时使用 `~/.local/share/neuroflight/data` |

本机路径遵守 XDG 目录配置。桌面程序版本来自 `desktop/Cargo.toml`，打包时与 `neuroflight.desktop.VERSION` 核对。Python 分发元数据保留旧检查点校验使用的版本，更新程序版本不重写实验清单。

## 构建

在 Ubuntu 24.04 amd64 准备 Rust 与 Cargo、GTK 3、WebKitGTK 4.1 的开发包、编译工具、OpenSSL、Zenity、通知服务、desktop-file-utils 和 dpkg-dev。构建验证使用 Rust 1.101.0，Rust、Python 与 JS 依赖由各自的锁文件固定。首次执行安装脚本会下载固定的工具和依赖。

```bash
./scripts/setup-cpu
./scripts/package-desktop
build/desktop-stage/opt/neuroflight/neuroflight-desktop --self-test
```

`--self-test` 在当前图形会话启动实际主窗口，检查界面、设置入口、后台连接和 WebGL 2，随后退出。请在没有其他桌面实例时使用。无图形环境可单独执行 Python、TypeScript 和 Node 测试。单独运行已安装版的示例可执行 `/opt/neuroflight/python/bin/python3.11 -I /opt/neuroflight/examples/custom_policy.py`。

## 故障排查

- 启动失败先看启动日志及数据盘挂载。软件不会因指定数据盘丢失就把实验写入当前目录。
- 只出现三维错误时检查 WebKitGTK、显卡驱动和 WebGL 2，可在页面重试或改用低功耗画质。此问题不需要终止后台训练。
- 软件的系统通知由运行中的工作站发出，完全退出后不常驻。命令提交超时时先刷新状态，避免重复启动。
- 日志导出只包括版本、架构、可用空间及最近几个软件日志片段。分享前仍应人工检查。

## 发行维护

发布前检查本机生产构建、实际训练与独立解包验证，确认无私有配置、实验产物或密钥。签名工具需要持有独立维护的 Ed25519 私钥，支持通过 `NEUROFLIGHT_SIGNING_KEY` 指定路径。只有公钥进入仓库。更新清单包含文件名、版本和摘要。

- `scripts/sign-desktop` 生成并验证 `release/update.json` 与 `update.sig`。下游自行发布时须替换自己的仓库地址、公钥和应用标识。
- `scripts/publish-desktop` 使用已登录的 GitHub CLI 发布。仅配置 SSH 推送时，通过临时的 `distribute/v*` 分支向 Actions 传送已签名的安装包。工作流检查源提交、签名、版本和摘要后，在源码提交上创建 Release。完成后核验附件并删除该临时分支，不把二进制并入主分支。
- 使用系统安装器安装更新。新版本仍需遵守历史配置、观测、奖励与检查点兼容契约，不能通过降低校验要求来兼容。

[1.1 桌面验收记录](desktop-verification-1.1.md) · [1.0 桌面版检修记录](desktop-verification.md)
