# PX4 SITL 与 ROS 2 遥测烟测

此配置运行单架无界面 Gazebo x500，并通过 ROS 2 Jazzy 只读接收 PX4 SITL 的惯性传感器和里程计消息。

## 运行

在仓库根目录执行。先检查 Compose 配置，再按需构建并运行。

```sh
./containers/sitl/smoke --config-only
./containers/sitl/smoke
```

配置检查使用 Python 3 标准库和 Docker Compose v2，可在没有 Docker 守护进程时运行。可以通过 `NEUROFLIGHT_COMPOSE_BIN` 指定已验证的独立 Compose 可执行文件。本仓库验证使用了 Compose v2.40.3。实际运行需要支持隔离网关模式的 Docker Engine 28 或更新版本，以及拉取 GHCR 镜像与构建时获取 GitHub 源码的网络。使用独立 Linux 虚拟机时，可通过已配置的 `DOCKER_CONTEXT` 选择其 Docker Engine。 [Docker Compose 配置命令](https://docs.docker.com/reference/cli/docker/compose/config/) · [Docker Engine 28 发布说明](https://docs.docker.com/engine/release-notes/28/)

## 隔离与验收

- PX4 使用独立内部网桥，禁用网桥网关。ROS 和 Agent 共用 PX4 的网络命名空间。运行时不映射端口、设备、主机目录或图形会话。两个服务均移除全部 Linux capabilities。
- Gazebo 宣布默认世界时钟和 x500 模型主题后，烟测订阅 `/fmu/out/sensor_combined` 与 `/fmu/out/vehicle_odometry`。60 秒内两个主题各收到至少 5 条时间戳递增且所检查字段为有限值的消息才通过。
- 运行结束或失败后删除本次容器及网络。构建镜像保留在 Docker 本地缓存。基础镜像按 Linux amd64 清单摘要锁定，`px4_msgs` 按发布版 commit 锁定，构建只接收本目录中列入 `.dockerignore` 白名单的文件。 [PX4 v1.18.0](https://github.com/PX4/PX4-Autopilot/releases/tag/v1.18.0) · [px4_msgs v1.18.0](https://github.com/PX4/px4_msgs/releases/tag/v1.18.0) · [PX4 中间件兼容表](https://docs.px4.io/v1.18/en/middleware/uxrce_dds#version-selection)
