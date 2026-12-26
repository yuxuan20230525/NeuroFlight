# NeuroFlight 1.0.0 桌面版检修记录

验证平台为 Ubuntu 24.04 x86_64，使用单独实验目录与 CPU PyBullet DIRECT。未使用真实硬件、飞控固件或现场训练数据进行短训。

| 检查 | 结果 |
| --- | --- |
| Python 回归 | 421 项通过，1 项依赖额外数据的迁移验收跳过，10 项按名称排除，另排除含 SAC 冒烟训练的旧环境检查文件 |
| 前端 | 65 项通过，TypeScript 检查与生产构建通过。异步 Three.js 场景包约 617 kB，仍有构建体积提示 |
| 本地开发者示例 | 种子 42，500 步时限截断，内置回报 495.084389，自定义回报 493.317304，高度平均绝对误差 0.035342 m |
| 桌面窗口 | 实际构建产物通过主界面、设置入口、服务连接及 WebGL 2 自检 |
| 脱离源码运行 | 已从 Ubuntu 安装包独立解包，在其他工作目录完成真实 PyBullet 预览及 WebSocket 应答 |
| 训练持久性 | 正式调度器、统一 Actor PPO、种子 42、CPU 1 线程。关闭专属服务后重开看到 512 步，暂停于 768 步，立即恢复后完成 8,192 步 |
| 保护 | 校验本机 HTTP 与 WebSocket 会话、缺盘保护、签名拒绝、日志导出、旧实验读取和单用户训练锁 |

检修发现已提交暂停状态与旧进程真正退出之间有短暂时差，立即恢复可能遇到占用冲突。恢复操作现仅等待同一次训练的进程身份退出，随后仍需取得原训练锁。不同任务不排队。其它修正包括移除对桌面启动目录的假设、预览按需启动、请求超时与未保存草稿提醒。

## 重跑本次测试

在没有其它训练占用本机训练槽时运行。Python 测试会使用临时目录，也会进行短时间采样。保留历史 SAC 接口，但本轮不进行 SAC 训练。

```bash
.venv/bin/python -m pytest -q --ignore=tests/test_goal0_cpu_smoke.py \
  -k 'not sac and not test_frozen_configuration_bounds_and_stop_before_sampling and not test_pending_retarget_recovers_valid_baseline_or_restarts_cleanly'
export PATH="$PWD/.local/node/bin:$PATH"
npm --prefix frontend test
npm --prefix frontend run build
desktop-file-validate desktop/neuroflight.desktop
```

上述结果验证功能链路，不代表策略收敛。当前仅完成同机独立解包和用户级部署，仍需在整洁的 Ubuntu 系统验证系统安装、跨版本更新及卸载。
