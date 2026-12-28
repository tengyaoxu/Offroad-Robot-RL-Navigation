<h1 align="center">Offroad-Robot-RL-Navigation</h1>

<p align="center"><strong>基于强化学习的越野轮式机器人自主导航</strong><br>
Off-road rover navigation with reinforcement learning</p>

<p align="center">ROS 2 Humble · Gazebo · Gymnasium · Stable-Baselines3<br>
<sub>本科毕业设计 主要开发期约为 2025 年 12 月至 2026 年 4 月。</sub></p>

<p align="center"><a href="https://tengyaoxu.github.io/Offroad-Robot-RL-Navigation/"><strong>交互演示 · Live demo</strong></a> · <a href="docs/training.svg">训练曲线</a> · <a href="docs/simulation.md">仿真接入</a> · <a href="UPSTREAM.md">来源与许可</a></p>

<table align="center">
<tr><th align="center">Inspect · 坡地巡检</th><th align="center">Island · 岛屿行驶</th></tr>
<tr>
<td align="center"><a href="docs/media/inspect.png"><img width="350" src="docs/media/inspect.png" alt="Inspect 地图中的光伏板、坡地和木桥"></a></td>
<td align="center"><a href="docs/media/island.jpg"><img width="350" src="docs/media/island.jpg" alt="OpenRobotics 的 Null Island 地图"></a></td>
</tr>
<tr>
<td align="center"><a href="docs/media/navigation.mp4">▶ 爬坡、转向和下坡</a> · 26 秒</td>
<td align="center"><a href="docs/media/island.mp4">▶ 穿过沙地驶向停机坪</a> · 11 秒</td>
</tr>
</table>
<p align="center"><sub>Gazebo 仿真 · 两段连续录屏均为 2 倍速 · <a href="UPSTREAM.md">地图与素材来源</a></sub></p>

## 小车怎样在坡地上控制航向？

在 Inspect 场景中，机器人爬上光伏板旁的斜坡，在坡顶转向，再沿坡面驶向木桥。蓝点记录了它走过的路线。本项目基于 [RoboTerrain](https://github.com/jackvice/RoboTerrain)，将目标导航建模为连续控制任务，比较 PPO 与 SAC 的训练过程，并提供 A* 与动态窗口法（DWA）规划代码。

以 [Inspect 课程环境](ros2_ws/src/sb3/environments/rover_env_test4.py) 的默认配置为例，策略决定车速和相对航向，航向控制器负责把转向意图换成角速度。

| 环节 | 实现 |
| --- | --- |
| 感知 | 对雷达扫描分段取最小值，得到 32 个距离值。加上三维位置、三个姿态角、目标距离与方位、线速度和角速度，构成 42 维观测。 |
| 决策 | 策略输出两个连续量，即线速度与相对航向。当前配置采用 PD 控制，限制角速度后通过 ROS 2 的 `/cmd_vel` 发送控制指令。 |
| 奖励 | 车头越对准目标，向目标靠近的收益越大。目标距离小于 0.5 m 时触发到达奖励，雷达近障判断另有惩罚。 |
| 课程学习 | 目标采样距离从 1 m 逐步增加到 2–3 m 和 5–6 m。第一阶段累计 20 万步或连续成功 10 次可升级，第二阶段需再连续成功 10 次。 |

## 一次六目标巡检

[![六个巡检目标的三维路线与平面路线](docs/media/trajectory.png)](docs/media/trajectory.png)

同一次仿真中，小车依次驶向六个目标。颜色表示车体高度，三维图放大了垂直方向以显示起伏。坐标从原始 SVG 反算，轨迹与上方视频来自不同运行。

## 训练与评估

- [巡检 PPO](ros2_ws/src/sb3/sb3_PPO_inspect.py) 默认导入[固定难度环境](ros2_ws/src/sb3/environments/rover_env_test3.py)。[课程学习版本](ros2_ws/src/sb3/environments/rover_env_test4.py)、[岛屿 PPO](ros2_ws/src/sb3/sb3_PPO_island.py) 和 [SAC](ros2_ws/src/sb3/sb3_SAC.py) 单独保留。
- [A*](ros2_ws/src/sb3/astar_planner.py) 搜索全局路径，[DWA](ros2_ws/src/sb3/dwa_planner.py) 采样局部速度。可继续查看[联合规划](ros2_ws/src/sb3/sb3_DWA.py)、[导航评估](ros2_ws/src/sb3/predict/evaluate_navigation.py)与[轨迹记录](ros2_ws/src/sb3/visualize.py)。
- [三组训练曲线](docs/training.svg) 展示平均回合奖励和长度。训练步数与日志频率不同，无法据此判定哪种算法的导航成功率更高。两段录屏均未核实策略版本。

## 本地检查

独立规划器测试只需 Python 和 NumPy，检查可达路径、封闭障碍、到达停车与速度约束。

```bash
python -m pip install numpy
python tests/test_planners.py -v
```

完整训练与回放需要机器人模型、场景网格、ROS 2 桥接和对应权重。此版本尚未在全新系统上验证端到端仿真。[仿真接入](docs/simulation.md) · [上游、许可与素材署名](UPSTREAM.md)

