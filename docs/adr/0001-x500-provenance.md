# ADR 0001 · X500 参数来源与物理近似

**状态** 已采用

## 决定

Goal 1 的 X500 参数来自 Goal 0 固定的 PX4 SITL v1.18.0 amd64 镜像，镜像清单摘要为 `sha256:4c08a74fc160a861bf41accb56c5cd212cef72109d178cbad63817842ca4c0bf`。包装的 `x500` 和 `x500_base` SDF 与 PX4 模型子模块提交 `bb0b9cf974acf4f1bcb5f5fcf80b88841562dea9` 逐字节一致。 [固定镜像](../compatibility.md) · [电机配置](https://github.com/PX4/PX4-gazebo-models/blob/bb0b9cf974acf4f1bcb5f5fcf80b88841562dea9/models/x500/model.sdf) · [基座与旋翼几何](https://github.com/PX4/PX4-gazebo-models/blob/bb0b9cf974acf4f1bcb5f5fcf80b88841562dea9/models/x500_base/model.sdf)

| 固定输入 | SHA-256 |
| --- | --- |
| `models/x500/model.sdf` | `cb76a4afd439f253a8c516b1fcd3528f80347619cfa46bebb620557054fbf125` |
| `models/x500_base/model.sdf` | `e807dca3406f7cd5cb3d545898601c3ec17e0e5242e25cf467a69df1812cf436` |
| `worlds/default.sdf` | `457a363a22c437b788a4aaf1e2335aa149efce4e5b988cdc108065663cd879b2` |

内置 YAML 配置保存基座和四个旋翼的质量、惯量、安装位置、转向和仿真参数，并加载为不可变对象。PyBullet 将旋翼零角位置的质量和惯量合并为单刚体，使用 SDF 的五个基座碰撞盒。合并质量约为 `2.0643076923 kg`，质心在基座原点上方 `0.0018691310 m`，质心惯量对角线约为 `(0.0238394807, 0.0239424055, 0.0439999537) kg·m²`。旋翼安装点以 SDF 机体 FLU 原点为基准，使用时考虑质心偏移。实验世界采用 `Z-up`。Generic 是独立的合成配置。 [X500 YAML](../../src/neuroflight/sim/pybullet/profiles/x500.yaml)

| 旋翼索引 | FLU 安装点，m | 转向 |
| --- | --- | --- |
| 0 | `(+0.174, -0.174, +0.060)` | 逆时针 |
| 1 | `(-0.174, +0.174, +0.060)` | 逆时针 |
| 2 | `(+0.174, +0.174, +0.060)` | 顺时针 |
| 3 | `(-0.174, -0.174, +0.060)` | 顺时针 |

## 后果

输入是四路虚拟目标推力，单位为 N。每个 `4 ms` 物理子步先由目标推力求目标转速，再以 `12.5 ms` 加速时间常数或 `25 ms` 减速时间常数更新状态。推力沿机体 `+Z`，大小为 `8.54858e-6 × ω²` N，其中 `ω` 以 rad/s 表示，上限为 `1000 rad/s`。偏航反扭矩与推力按 `0.016 N·m/N` 换算，方向与旋翼转向相反。

Goal 1 的旋翼速度来自仿真内核状态。Gazebo 8.15.0 的实现从物理关节读回有符号速度并乘上减速比例，再计算叶片力和力矩。Goal 1 直接积分虚拟旋翼状态，将其用于同一步的推力计算。该近似省去了实际关节、横向旋翼气动、旋翼碰撞和 Gazebo 关节读回延迟。Goal 0 的 Gazebo 模型没有启用独立的旋翼速度反馈主题。 [Gazebo 关节速度与滤波实现](https://github.com/gazebosim/gz-sim/blob/446a44335a45b704b4d36dabcc5508ee34eeb3d8/src/systems/multicopter_motor_model/MulticopterMotorModel.cc#L562-L690)
