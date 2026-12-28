# 来源和变更说明

这份研究代码以 [jackvice/RoboTerrain](https://github.com/jackvice/RoboTerrain) 为基础。开发工作区基于提交 `3e10165ccabc85f970c10d86ba0fb8d5f2669fd8`，本项目包含本地修改与新增脚本。

上游论文为 Jack M. Vice 和 Gita Sukthankar 的 [DUnE: A Versatile Dynamic Unstructured Environment for Off-Road Navigation](https://doi.org/10.3390/robotics14040035)。上游代码许可及附带的第三方说明见 [LICENSE-RoboTerrain.txt](LICENSE-RoboTerrain.txt) 和 [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)。

## 本地研究工作区

对照原工作区的 Git 索引，`sb3_SAC.py`、`discrete_rover_env_fused.py` 和 `leo_rover_env_fused.py` 的内容存在差异。其他选入的训练、环境、规划和制图脚本没有出现在该索引中。这些脚本可能沿用上游实现，原有署名与许可说明予以保留。

本次整理保留了原代码中已有的作者说明，并标注研究版本。两个融合环境的日志路径改为工作目录下的 `logs/episode_logs`。DWA 的工作区根据脚本路径定位。巡检 PPO 入口的注释说明了当前生效的环境版本。算法参数未改动。

## 附带材料

训练图由 TensorBoard 标量整理，未附原始日志、逐点数据或权重。独立规划器测试为整理时补充。上游许可说明针对相应上游内容。

## 地图与视频

- Inspect 场景图取自 2026 年 5 月 25 日的毕业设计仿真截图。巡检视频取自 6 月 27 日的原始录屏 00:42–01:34。三维与俯视轨迹根据 6 月 5 日的原始 SVG 坐标与投影重建，使用同一套车体高度色标。该图与录屏来自不同实验。
- Island 场景使用 OpenRobotics 的 [Null Island 第 4 版](https://app.gazebosim.org/OpenRobotics/fuel/models/Null%20Island)。地图图像为 OpenRobotics 在 Gazebo Fuel 发布的[原始预览图](https://fuel.gazebosim.org/1.0/OpenRobotics/models/Null%20Island/4/files/thumbnails/1.jpg)，保留原图，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。视频取自本项目 Island 测试录屏 00:05–00:27。
- 两段视频分别截取一段连续的 Gazebo 运行画面，裁去桌面和工具窗口，均按 2 倍速播放。录屏没有标明策略版本。
