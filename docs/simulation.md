# 仿真接入说明

[回到项目主页](../README.md)

可以在本地运行独立的规划器测试。要进一步搭建完整仿真，还需要核对下列资源和接口。

## 原实验环境

- Ubuntu 22.04，ROS 2 Humble，Gazebo 和 ROS–Gazebo 桥接。原工程依赖 `rclpy`、`ros_gz_interfaces`、`geometry_msgs`、`sensor_msgs`、`nav_msgs` 等 ROS 包。
- Python 训练代码使用 Gymnasium、Stable-Baselines3、PyTorch、NumPy、transforms3d 和 TensorBoard。视觉分支另有 OpenCV、cv_bridge 和 gazebo_msgs 等依赖，部分脚本在导入阶段就加载这些模块。SAC 新建训练时将计算设备设为 CUDA。
- 轨迹图涉及 Matplotlib 与 Tk。部分插图脚本需要中文字体。依赖版本尚未在全新环境中锁定验证。

## 恢复仿真前要检查的条件

1. **场景和机器人**　参考 [RoboTerrain](https://github.com/jackvice/RoboTerrain) 的工程结构。原实验的巡检启动文件使用 `inspection_simple_fast.world` 与 `camera_rover_4wd_new.sdf`，还依赖地图网格、插件、位姿转换和服务桥接。原版上游工程与本地改动存在差异，不能假定替换目录后就会复现实验。
2. **地图一致性**　当前 DWA 评估脚本把 `inspect` 映射到 `inspection_simple.world`。原训练启动文件默认指向另一个场景文件。比较方法前应核对两者的障碍物、坐标系和实际加载的静态网格。
3. **话题和服务**　巡检 PPO 环境订阅 `/scan`、`/imu/data`、`/odometry/wheels` 和 `/rover/pose_array`，并向 `/cmd_vel` 发布指令。检查 `/world/inspect/set_pose` 与 `/world/inspect/control` 服务。运行时使用独立仿真域，不要与真实底盘共用速度指令话题。
4. **课程版本**　巡检 PPO 入口当前导入 `rover_env_test3`，用于无课程学习。PPO 课程环境位于 `rover_env_test4`，需要单独切换导入并留存所用版本。SAC 导入 `rover_env_test2`。不同脚本不能仅凭编号互换。
5. **评估输入**　PPO 导航评估脚本位于 `predict/`，其导入需要能找到 `ros2_ws/src/sb3`。脚本按不含 `.zip` 后缀的检查点路径推断匹配的 `VecNormalize` 文件。SAC 的命名规则不同。不要加载来源不明的模型或 pickle 文件。

训练参数和阶段切换条件可直接在源文件中查看。这里没有声称当前代码快照与每个历史检查点完全一致。
