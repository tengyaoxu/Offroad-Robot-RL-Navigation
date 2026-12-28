# Research snapshot for off-road navigation, based on jackvice/RoboTerrain.
# Local project version; see UPSTREAM.md for attribution and changes.
## 用于测试的环境，包含了之前版本的各种功能（课程学习、PID航向控制、翻车检测、卡住检测、碰撞检测、过远检测等），并加入了轨迹记录功能。
# 加入轨迹记录功能，加载 libignition-gazebo-breadcrumbs-system.so（Ignition Gazebo 6 内置），通过 /breadcrumbs/deploy 触发面包屑部署。
import gymnasium as gym
import numpy as np
import rclpy
import time
import math
from geometry_msgs.msg import Twist, Pose, PoseArray
from std_msgs.msg import Empty
from sensor_msgs.msg import LaserScan, Imu
from nav_msgs.msg import Odometry
from transforms3d.euler import quat2euler
from gymnasium import spaces
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from collections import deque

from ros_gz_interfaces.srv import SetEntityPose, ControlWorld
from ros_gz_interfaces.msg import WorldControl


class RoverEnv(gym.Env):
    """Custom Environment that follows gymnasium interface"""
    metadata = {'render_modes': ['human']}

    def __init__(self, size=(64, 64), length=2000, scan_topic='/scan', imu_topic='/imu/data',
                 cmd_vel_topic='/cmd_vel', camera_topic='/camera/image_raw', world_n='inspect',
                 connection_check_timeout=30, lidar_points=32, max_lidar_range=12.0):

        super().__init__()

        # Initialize ROS2 node
        rclpy.init()
        from rclpy.parameter import Parameter
        self.node = rclpy.create_node(
            'turtlebot_controller',
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)]
        )
        self.world_name = world_n

        self.set_pose_client = self.node.create_client(
            SetEntityPose, '/world/' + self.world_name + '/set_pose')
        if not self.set_pose_client.wait_for_service(timeout_sec=2.0):
            self.node.get_logger().warn(f'SetEntityPose service not available for {self.world_name}')

        self.control_client = self.node.create_client(
            ControlWorld, '/world/' + self.world_name + '/control')
        if not self.control_client.wait_for_service(timeout_sec=2.0):
            self.node.get_logger().warn(f'ControlWorld service not available for {self.world_name}')

        self.current_linear_velocity = 0.0
        self.current_angular_velocity = 0.0
        self.direct_angular_control = False  # True → action[1] is rad/s directly

        # Environment parameters
        self.lidar_points = lidar_points
        self.max_lidar_range = max_lidar_range
        self.lidar_data = np.zeros(self.lidar_points, dtype=np.float32)
        self._length = 1000  # steps per target
        self._step = 0
        self._received_scan = False
        self.lidar_timeout_count = 0
        self.total_steps = 0
        self.episode_reward = 0.0
        self.last_speed = 0.0
        self.current_pitch = 0.0
        self.current_roll = 0.0
        self.current_yaw = 0.0
        self.rover_position = np.zeros(3, dtype=np.float32)
        self._goal_achieved = False
        self._pending_soft_reset = False

        self.stuck_threshold = 0.001
        self.stuck_window = 400
        self.stuck_penilty = -25.0
        self.position_history = deque(maxlen=self.stuck_window)

        # Curriculum learning: 0=easy (1 m) → 1=medium (2–3 m) → 2=hard (5–6 m)
        self._curriculum_level = 0
        self.consecutive_successes = 0
        self.curriculum_switch_steps = 200000
        self.curriculum_success_threshold = 10          # easy → medium
        self.curriculum_medium_to_hard_threshold = 10  # medium → hard

        # Collision detection
        self.collision_window = 15
        self.collision_count = 0

        # PID heading controller
        self.Kp = 2.0
        self.Ki = 0.0
        self.Kd = 0.1
        self.integral_error = 0.0
        self.last_error = 0.0
        self.max_angular_velocity = 7.0

        # Flip / penetration detection
        self._prev_z_for_penetration = 0.0

        # Ground truth pose
        self.current_pose = Pose()
        self.current_pose.position.x = 0.0
        self.current_pose.position.y = 0.0
        self.current_pose.position.z = 0.0
        self.current_pose.orientation.w = 1.0

        self.target_positions_x = 0.0
        self.target_positions_y = 0.0
        self.previous_distance = None

        print('world is', self.world_name)

        self.general_penility = -20
        if self.world_name == 'inspect':
            self.rand_x_range = (-2, 0)
            self.rand_y_range = (-2, 0)
            self.too_far_away_low_x = -18
            self.too_far_away_high_x = 18
            self.too_far_away_low_y = -18
            self.too_far_away_high_y = 18
            self.too_far_away_penilty = -10
        elif self.world_name == 'island':
            self.rand_x_range = (-4, 4)
            self.rand_y_range = (-4, 4)
            self.too_far_away_low_x = -20
            self.too_far_away_high_x = 10
            self.too_far_away_low_y = -20
            self.too_far_away_high_y = 20
            self.too_far_away_penilty = -10
        else:
            self.rand_x_range = (-4, 4)
            self.rand_y_range = (-4, 4)
            self.too_far_away_low_x = -30
            self.too_far_away_high_x = 30
            self.too_far_away_low_y = -30
            self.too_far_away_high_y = 30
            self.too_far_away_penilty = -10

        self.goal_reward = 100
        self.target_bound = 15.0  # 目标点选择范围

        self.last_time = self.node.get_clock().now().nanoseconds / 1e9

        # Action space
        self.action_space = spaces.Box(
            low=np.array([-0.3, -np.pi]),
            high=np.array([1.0, np.pi]),
            dtype=np.float32
        )

        self.episode_number = 0

        self.observation_space = spaces.Dict({
            'lidar': spaces.Box(low=0, high=max_lidar_range,
                                shape=(lidar_points,), dtype=np.float32),
            'pose': spaces.Box(low=np.array([-30.0, -30.0, -10.0]),
                               high=np.array([30.0, 30.0, 10.0]), dtype=np.float32),
            'imu': spaces.Box(low=np.array([-np.pi, -np.pi, -np.pi]),
                              high=np.array([np.pi, np.pi, np.pi]), dtype=np.float32),
            'target': spaces.Box(low=np.array([0, -np.pi]),
                                 high=np.array([100, np.pi]),
                                 shape=(2,), dtype=np.float32),
            'velocities': spaces.Box(low=np.array([-10.0, -10.0]),
                                     high=np.array([10.0, 10.0]),
                                     shape=(2,), dtype=np.float32),
        })

        # Trajectory recording via Ignition Gazebo Breadcrumbs system
        self.breadcrumbs_pub = self.node.create_publisher(Empty, '/breadcrumbs/deploy', 10)
        self._traj_publish_every = 2        # deploy breadcrumb every N steps 每2步放一个面包屑
        self.breadcrumbs_enabled = True     # can be toggled externally to suppress Gazebo crumbs

        # Publishers / subscribers
        self.publisher = self.node.create_publisher(Twist, cmd_vel_topic, 10)

        self.lidar_subscriber = self.node.create_subscription(
            LaserScan, scan_topic, self.lidar_callback, 10)

        self.imu_subscriber = self.node.create_subscription(
            Imu, imu_topic, self.imu_callback, 10)

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.pose_array_subscriber = self.node.create_subscription(
            PoseArray, '/rover/pose_array', self.pose_array_callback, qos_profile)

        self.odom_subscriber = self.node.create_subscription(
            Odometry, '/odometry/wheels', self.odom_callback, 10)

        self._robot_connected = self._check_robot_connection(timeout=connection_check_timeout)
        if not self._robot_connected:
            self.node.get_logger().warn("No actual robot detected. Running in simulation mode.")



    def heading_controller(self, desired_heading, current_heading):
        now = self.node.get_clock().now().nanoseconds / 1e9
        dt = now - self.last_time
        if dt <= 0:
            dt = 1e-6
        self.last_time = now

        error = math.atan2(
            math.sin(desired_heading - current_heading),
            math.cos(desired_heading - current_heading)
        )
        self.integral_error += error * dt
        derivative_error = (error - self.last_error) / dt
        self.last_error = error

        control = (self.Kp * error
                   + self.Ki * self.integral_error
                   + self.Kd * derivative_error)
        return np.clip(control, -self.max_angular_velocity, self.max_angular_velocity)



    def too_far_away(self):
        x = self.current_pose.position.x
        y = self.current_pose.position.y
        if (x < self.too_far_away_low_x or x > self.too_far_away_high_x or
                y < self.too_far_away_low_y or y > self.too_far_away_high_y):
            print(f'too far, x, y is {x} {y} , episode done. ************** reward '
                  f'{self.too_far_away_penilty}')
            return True
        return False


    def is_robot_flipped(self):
        """Return failure string or False. Terrain-height-agnostic penetration detection."""
        if self._step < 20:
            return False

        FLIP_THRESHOLD = 1.57  # ~90°
        if abs(self.current_roll) > FLIP_THRESHOLD:
            print('flipped')
            return 'roll_left' if self.current_roll > 0 else 'roll_right'
        if abs(self.current_pitch) > FLIP_THRESHOLD:
            print('flipped')
            return 'pitch_forward' if self.current_pitch < 0 else 'pitch_backward'

        # Terrain penetration: commanded speed present but rover not moving,
        # AND z is actively sinking. Uses relative z-delta so it works on any terrain.
        cmd_speed = abs(self.last_speed)
        actual_speed = abs(self.current_linear_velocity)
        velocity_mismatch = cmd_speed > 0.1 and actual_speed < 0.05

        z_delta = self.current_pose.position.z - self._prev_z_for_penetration
        z_sinking = z_delta < -0.05  # sinking more than 5 cm per step
        self._prev_z_for_penetration = self.current_pose.position.z

        if velocity_mismatch and z_sinking:
            print(f"Terrain penetration: cmd={cmd_speed:.2f}, "
                  f"actual={actual_speed:.2f}, z_delta={z_delta:.3f}")
            return 'terrain_penetration'

        return False



    def _sample_new_target(self):
        """
        Sample a target from the rover's current position, within map bounds.
        Level 0: 1 m; level 1: 2–3 m; level 2: 5–6 m.
        Falls back toward map centre if rover is near an edge.
        """
        cx = self.current_pose.position.x
        cy = self.current_pose.position.y

        if self._curriculum_level == 0:
            dist_low, dist_high = 1.0, 1.0
        elif self._curriculum_level == 1:
            dist_low, dist_high = 2.0, 3.0
        else:
            dist_low, dist_high = 5.0, 6.0

        for _ in range(200):
            angle = np.random.uniform(0, 2 * math.pi)
            dist  = np.random.uniform(dist_low, dist_high)
            tx = cx + dist * math.cos(angle)
            ty = cy + dist * math.sin(angle)
            if ((-self.target_bound < tx < self.target_bound) and
                    (-self.target_bound < ty < self.target_bound)):
                return tx, ty

        # Fallback: aim toward map centre
        angle_to_centre = math.atan2(-cy, -cx)
        dist = np.random.uniform(dist_low, dist_high)
        tx = cx + dist * math.cos(angle_to_centre)
        ty = cy + dist * math.sin(angle_to_centre)
        tx = np.clip(tx, -self.target_bound, self.target_bound)
        ty = np.clip(ty, -self.target_bound, self.target_bound)
        print(f"Target fallback toward centre: ({tx:.2f}, {ty:.2f})")
        return tx, ty

    def _deploy_breadcrumb(self):
        """Send an Empty message to trigger a breadcrumb deploy in Gazebo."""
        self.breadcrumbs_pub.publish(Empty())
        rclpy.spin_once(self.node, timeout_sec=0.001)

    def _try_advance_curriculum(self):
        # Level 0 → 1: easy (1 m) → medium (2–3 m)
        if self._curriculum_level == 0:
            if (self.total_steps >= self.curriculum_switch_steps
                    or self.consecutive_successes >= self.curriculum_success_threshold):
                self._curriculum_level = 1
                self.consecutive_successes = 0
                print(f'[Curriculum] easy → medium (2–3 m targets) '
                      f'at step {self.total_steps}')
        # Level 1 → 2: medium (2–3 m) → hard (5–6 m)
        elif self._curriculum_level == 1:
            if self.consecutive_successes >= self.curriculum_medium_to_hard_threshold:
                self._curriculum_level = 2
                self.consecutive_successes = 0
                print(f'[Curriculum] medium → hard (5–6 m targets) '
                      f'at step {self.total_steps}')


    # ------------------------------------------------------------------ #
    #  step()                                                              #
    # ------------------------------------------------------------------ #

    def step(self, action):
        """
        Execute one environment step.

        Termination logic:
          - Flip / terrain penetration  → done=True (hard reset — new position)
          - Stuck (no movement)         → done=True (hard reset — new position)
          - Out of bounds               → done=True (hard reset — new position)
          - Persistent collision        → done=True (hard reset — new position)
          - Lidar timeout               → done=True (hard reset — new position)
          - Goal reached (dist < 0.5m)  → done=True (soft reset — rover stays, new target)
          - Per-target timeout (500 steps) → done=True (soft reset — rover stays, new target)

        SB3 automatically calls reset() on done=True. reset() checks internal
        _pending_soft_reset flag to decide whether to teleport or stay in place.
        """
        self.total_steps += 1
        self._try_advance_curriculum()

        # ── Breadcrumbs deploy ────────────────────────────────────────────
        if self.breadcrumbs_enabled and self.total_steps % self._traj_publish_every == 0:
            self._deploy_breadcrumb()

        # --- persistent collision ---
        if self.collision_count > self.collision_window:
            self.collision_count = 0
            self.consecutive_successes = 0
            self.episode_reward += self.general_penility
            print(f'stuck in collision, ending episode, '
                  f'episode_return={self.episode_reward:.3f}')
            return (self.get_observation(), self.general_penility, True, False,
                    {'need_hard_reset': True})

        # --- flip / terrain penetration ---
        flip_status = self.is_robot_flipped()
        if flip_status:
            print('Robot flipped/stuck:', flip_status, '— hard reset required')
            penalty = self.general_penility if self._step > 500 else 0
            self.consecutive_successes = 0
            self.episode_reward += penalty
            print(f'episode_return={self.episode_reward:.3f}')
            return (self.get_observation(), penalty, True, False,
                    {'need_hard_reset': True})

        # --- position history (O(1) with deque) ---
        self.position_history.append(
            (self.current_pose.position.x, self.current_pose.position.y))

        # --- stuck detection ---
        if len(self.position_history) >= self.stuck_window:
            start_pos = self.position_history[0]
            end_pos   = self.position_history[-1]
            distance_moved = math.sqrt((end_pos[0] - start_pos[0])**2 +
                                       (end_pos[1] - start_pos[1])**2)
            if distance_moved < self.stuck_threshold:
                print(f'Robot stuck, moved {distance_moved:.4f}m in {self.stuck_window} steps')
                self.consecutive_successes = 0
                self.episode_reward += self.stuck_penilty
                print(f'episode_return={self.episode_reward:.3f}')
                return (self.get_observation(), self.stuck_penilty, True, False,
                        {'need_hard_reset': True})

        # --- out of bounds ---
        if self.too_far_away():
            self.consecutive_successes = 0
            self.episode_reward += self.too_far_away_penilty
            print(f'episode_return={self.episode_reward:.3f}')
            return (self.get_observation(), self.too_far_away_penilty, True, False,
                    {'need_hard_reset': True})

        # --- wait for lidar ---
        timeout_counter = 0
        while not self._received_scan and timeout_counter < 100:
            rclpy.spin_once(self.node, timeout_sec=0.01)
            timeout_counter += 1
        if not self._received_scan:
            self.lidar_timeout_count += 1
            print(f"Warning: Lidar timeout ({self.lidar_timeout_count}), using old data!")
            if self.lidar_timeout_count > 1:
                print("Lidar timeout > 1, terminating episode")
                self.consecutive_successes = 0
                self.episode_reward += self.general_penility
                print(f'episode_return={self.episode_reward:.3f}')
                return (self.get_observation(), self.general_penility, True, False,
                        {'need_hard_reset': False})
        self._received_scan = False

        # --- apply action ---
        speed = float(action[0])

        if self.direct_angular_control:
            angular_velocity = float(action[1])
        else:
            relative_heading_command = float(action[1])
            desired_heading = self.current_yaw + relative_heading_command
            angular_velocity = self.heading_controller(desired_heading, self.current_yaw)

        twist = Twist()
        twist.linear.x = speed
        twist.angular.z = angular_velocity
        self.publisher.publish(twist)
        self.last_speed = speed

        # --- reward ---
        reward = self.task_reward()
        self.episode_reward += reward

        # --- goal reached: end episode (soft reset, rover stays) ---
        if self._goal_achieved:
            steps_used = self._step + 1
            self._goal_achieved = False
            self.consecutive_successes += 1
            self._try_advance_curriculum()
            print(f'目标到达 in {steps_used} steps, '
                  f'episode_return={self.episode_reward:.3f}, '
                  f'consecutive_successes={self.consecutive_successes}')
            self._pending_soft_reset = True
            return (self.get_observation(), reward, True, False,
                    {'need_hard_reset': False})

        # --- step counter ---
        self._step += 1

        # --- per-target timeout: end episode, keep rover position for next ---
        if self._step >= self._length:
            self.consecutive_successes = 0
            print(f'超时! episode_return={self.episode_reward:.3f}, '
                  f'consecutive_successes={self.consecutive_successes}')
            self._pending_soft_reset = True
            return (self.get_observation(), reward, False, True,
                    {'need_hard_reset': False})

        # --- periodic log ---
        observation = self.get_observation()
        if self.total_steps % 1000 == 0:
            tgt = observation["target"]
            print(
                f"Step {self.total_steps}: "
                f"pose ({self.current_pose.position.x:.2f}, "
                f"{self.current_pose.position.y:.2f}, "
                f"{self.current_pose.position.z:.2f}), "
                f"rpy ({math.degrees(self.current_roll):.1f}, "
                f"{math.degrees(self.current_pitch):.1f}, "
                f"{math.degrees(self.current_yaw):.1f})°, "
                f"speed {speed:.2f} | "
                f"target ({self.target_positions_x:.2f}, {self.target_positions_y:.2f}), "
                f"dist {tgt[0]:.3f}, angle {math.degrees(tgt[1]):.1f}°, "
                f"reward {reward:.3f}"
            )

        return (observation, reward, False, False,
                {'steps': self._step, 'total_steps': self.total_steps,
                 'reward': reward, 'need_hard_reset': False})


    # ------------------------------------------------------------------ #
    #  Observations / rewards                                              #
    # ------------------------------------------------------------------ #

    def get_observation(self):
        return {
            'lidar': self.lidar_data,
            'pose': self.rover_position,
            'imu': np.array([self.current_pitch, self.current_roll, self.current_yaw],
                            dtype=np.float32),
            'target': self.get_target_info(),
            'velocities': np.array([self.current_linear_velocity,
                                    self.current_angular_velocity], dtype=np.float32)
        }


    def get_target_info(self):
        if self.current_pose is None:
            return np.array([0.0, 0.0], dtype=np.float32)
        cx = self.current_pose.position.x
        cy = self.current_pose.position.y
        distance = math.sqrt((cx - self.target_positions_x)**2 +
                             (cy - self.target_positions_y)**2)
        target_heading = math.atan2(self.target_positions_y - cy,
                                    self.target_positions_x - cx)
        relative_angle = math.atan2(math.sin(target_heading - self.current_yaw),
                                    math.cos(target_heading - self.current_yaw))
        return np.array([distance, relative_angle], dtype=np.float32)


    def task_reward(self):
        final_reward_multiplier = 1.5
        collision_threshold = 0.3  # was 0.15 (was below lidar min_range, never triggered)
        collision_penalty = -10.0
        success_distance = 0.5
        distance_delta_scale = 2.0  # was 0.3

        info = self.get_target_info()
        current_distance = info[0]
        heading_diff     = info[1]

        if self.previous_distance is None:
            self.previous_distance = current_distance
            return 0.0

        if current_distance < success_distance:
            self._goal_achieved = True
            return self.goal_reward

        min_distance = np.min(self.lidar_data[np.isfinite(self.lidar_data)])
        if min_distance < collision_threshold:
            self.collision_count += 1
            print('Collision!')
            return collision_penalty

        distance_delta = self.previous_distance - current_distance

        heading_diff    = math.atan2(math.sin(heading_diff), math.cos(heading_diff))
        abs_heading_diff = abs(heading_diff)

        if abs_heading_diff <= math.pi / 2:
            heading_alignment = 1.0 - (2 * abs_heading_diff / math.pi)
        else:
            heading_alignment = -2 * (abs_heading_diff - math.pi / 2) / math.pi
        heading_reward = 0.5 * heading_alignment  # was 0.01

        heading_weight = max(0.3, heading_alignment)
        if abs(distance_delta) > 0.001:
            distance_reward = distance_delta * distance_delta_scale * heading_weight
        else:
            distance_reward = -0.2 * (1.0 - heading_weight)  # was -0.01

        forward_bonus    =  0.2 * max(0.0,  self.last_speed)   # was 0.05
        backward_penalty = -0.10 * max(0.0, -self.last_speed)
        turn_penalty     = -0.0015 * abs(self.current_angular_velocity)

        reward = ((distance_reward * final_reward_multiplier) + heading_reward
                  + forward_bonus + backward_penalty + turn_penalty)

        self.previous_distance = current_distance
        return reward


    # ------------------------------------------------------------------ #
    #  reset()                                                            #
    # ------------------------------------------------------------------ #

    def reset(self, seed=None, options=None):
        """
        Reset the environment.

        Two modes:
          - Soft reset (_pending_soft_reset=True): triggered by goal reached or
            per-target timeout. Rover stays in place; only counters and target
            are refreshed.
          - Hard reset (default): physically teleport the rover to a new random
            spawn. Triggered by flip, stuck, out-of-bounds, collision, or lidar
            timeout.
        """
        super().reset(seed=seed)

        # --- soft reset: timeout case, rover stays in place ---
        if self._pending_soft_reset:
            self._pending_soft_reset = False
            self._step = 0
            self.episode_reward = 0.0
            self._goal_achieved = False
            self.position_history.clear()
            self.lidar_timeout_count = 0
            self.collision_count = 0
            self.previous_distance = None
            self.integral_error = 0.0
            self.last_error = 0.0
            self.episode_number += 1

            # ── Breadcrumbs: flush at episode boundary ─────────────────
            if self.breadcrumbs_enabled:
                self._deploy_breadcrumb()

            # Stop rover before sampling new target
            stop_twist = Twist()
            stop_twist.linear.x = 0.0
            stop_twist.angular.z = 0.0
            self.publisher.publish(stop_twist)
            for _ in range(20):
                rclpy.spin_once(self.node, timeout_sec=0.01)

            self.target_positions_x, self.target_positions_y = self._sample_new_target()
            print(f'[Soft reset] new target at current position: '
                  f'({self.target_positions_x:.2f}, {self.target_positions_y:.2f})')
            return self.get_observation(), {}

        # --- hard reset: full teleport ---
        print(f'################ {self.world_name} Environment Reset (hard)')

        # ── Breadcrumbs: deploy at final position before teleport ────────
        if self.breadcrumbs_enabled:
            self._deploy_breadcrumb()

        # Drain residual angular velocity before pausing physics
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.publisher.publish(twist)
        for _ in range(10):
            rclpy.spin_once(self.node, timeout_sec=0.01)

        self.collision_count = 0
        self.episode_reward = 0.0
        self.lidar_timeout_count = 0
        self.position_history.clear()
        self.integral_error = 0.0
        self.last_error = 0.0

        x_insert = np.random.uniform(*self.rand_x_range)
        y_insert = np.random.uniform(*self.rand_y_range)
        z_insert = -0.5 if self.world_name == 'inspect' else 1.0

        final_yaw = np.random.uniform(-np.pi, np.pi)
        print(f"Generated heading: {math.degrees(final_yaw):.2f}°")
        final_yaw = np.arctan2(np.sin(final_yaw), np.cos(final_yaw))
        quat_w = np.cos(final_yaw / 2)
        quat_z = np.sin(final_yaw / 2)

        try:
            req = SetEntityPose.Request()
            req.entity.name = "rover_zero4wd"
            req.pose.position.x = float(x_insert)
            req.pose.position.y = float(y_insert)
            req.pose.orientation.x = 0.0
            req.pose.orientation.y = 0.0
            req.pose.orientation.z = float(quat_z)
            req.pose.orientation.w = float(quat_w)

            ctrl_req = ControlWorld.Request()
            ctrl_req.world_control = WorldControl()

            # 1. Pause physics
            ctrl_req.world_control.pause = True
            rclpy.spin_until_future_complete(
                self.node, self.control_client.call_async(ctrl_req), timeout_sec=1.0)

            # 2. Teleport to z_insert
            req.pose.position.z = float(z_insert)
            future = self.set_pose_client.call_async(req)
            rclpy.spin_until_future_complete(self.node, future, timeout_sec=1.0)
            if future.result() is not None and future.result().success:
                print(f"Initial pose set at z={z_insert:.1f}")
            else:
                print(f"Warning: initial set_pose may have failed at z={z_insert:.1f}")

            # 3. Step-descent while paused (no velocity accumulation)
            DESCENT_STEP = 0.3
            SAFE_Z = 0.15
            current_z = z_insert
            while current_z > SAFE_Z:
                next_z = max(current_z - DESCENT_STEP, SAFE_Z)
                req.pose.position.z = float(next_z)
                rclpy.spin_until_future_complete(
                    self.node, self.set_pose_client.call_async(req), timeout_sec=0.5)
                current_z = next_z

            # 4. Resume physics for short free-fall
            ctrl_req.world_control.pause = False
            rclpy.spin_until_future_complete(
                self.node, self.control_client.call_async(ctrl_req), timeout_sec=1.0)

            # 5. Verify x/y actually moved; retry up to 3 times
            for attempt in range(3):
                for _ in range(20):
                    rclpy.spin_once(self.node, timeout_sec=0.01)
                dx = abs(self.current_pose.position.x - x_insert)
                dy = abs(self.current_pose.position.y - y_insert)
                if dx < 1.5 and dy < 1.5:
                    print(f"set_pose verified (attempt {attempt + 1}): "
                          f"rover at ({self.current_pose.position.x:.2f}, "
                          f"{self.current_pose.position.y:.2f})")
                    break
                print(f"set_pose mismatch (attempt {attempt + 1}): "
                      f"expected ({x_insert:.2f}, {y_insert:.2f}), "
                      f"actual ({self.current_pose.position.x:.2f}, "
                      f"{self.current_pose.position.y:.2f}). Retrying...")
                ctrl_req.world_control.pause = True
                rclpy.spin_until_future_complete(
                    self.node, self.control_client.call_async(ctrl_req), timeout_sec=1.0)
                req.pose.position.z = float(z_insert)
                rclpy.spin_until_future_complete(
                    self.node, self.set_pose_client.call_async(req), timeout_sec=1.0)
                ctrl_req.world_control.pause = False
                rclpy.spin_until_future_complete(
                    self.node, self.control_client.call_async(ctrl_req), timeout_sec=1.0)

            # 6. Wait for landing: 10/15 consecutive frames z-stable, not hovering above SAFE_Z
            actual_z = SAFE_Z
            consecutive_bad_pose = 0
            for i in range(300):
                rclpy.spin_once(self.node, timeout_sec=0.01)
                raw_z = self.current_pose.position.z

                if math.isnan(raw_z) or math.isinf(raw_z) or abs(raw_z) > 200.0:
                    consecutive_bad_pose += 1
                    if consecutive_bad_pose > 20:
                        print(f"Pose data keeps invalid (z={raw_z}), force-landing")
                        break
                    continue
                consecutive_bad_pose = 0
                actual_z = raw_z

                if abs(self.current_pitch) < 0.3 and abs(self.current_roll) < 0.3:
                    z1 = actual_z
                    stable_z_count = 0
                    for _ in range(15):
                        rclpy.spin_once(self.node, timeout_sec=0.01)
                        z_check = self.current_pose.position.z
                        if abs(z_check - z1) < 0.02:
                            stable_z_count += 1
                        else:
                            z1 = z_check
                            stable_z_count = 0
                    z2 = self.current_pose.position.z
                    if stable_z_count >= 10:
                        # Reject hovering on obstacles (z must be near ground)
                        # z2 should be at or below SAFE_Z + 0.3 m (works on any terrain).
                        if z2 > SAFE_Z + 0.3:
                            print(f"False landing at z={z2:.2f} (on obstacle), keep waiting")
                            continue
                        print(f"Rover landed at z≈{z2:.2f}, "
                              f"dropped {SAFE_Z - z2:.2f}m from SAFE_Z")
                        break

                if i >= 250:
                    print(f"Descent timeout, force-landing at z≈{actual_z:.2f}")
                    break

        except Exception as e:
            print(f"Error in hard reset: {e}")

        # Reset counters
        self._step = 0
        self.previous_distance = None
        self._prev_z_for_penetration = self.current_pose.position.z

        # Sample first target near new spawn position
        self.target_positions_x, self.target_positions_y = self._sample_new_target()
        print(f'New target x,y: ({self.target_positions_x:.2f}, {self.target_positions_y:.2f})')

        # Final stability wait (15 consecutive stable frames)
        stable_count = 0
        for _ in range(100):
            rclpy.spin_once(self.node, timeout_sec=0.01)
            if abs(self.current_pitch) < 0.3 and abs(self.current_roll) < 0.3:
                stable_count += 1
                if stable_count >= 15:
                    break
            else:
                stable_count = 0

        observation = self.get_observation()

        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.publisher.publish(twist)
        print(self.node.get_clock().now().nanoseconds / 1e9)

        self.episode_number += 1
        return observation, {}


    # ------------------------------------------------------------------ #
    #  Rendering / lifecycle                                               #
    # ------------------------------------------------------------------ #

    def render(self):
        pass

    def close(self):
        self.node.destroy_node()
        rclpy.shutdown()


    # ------------------------------------------------------------------ #
    #  ROS callbacks                                                       #
    # ------------------------------------------------------------------ #

    def pose_array_callback(self, msg):
        if msg.poses:
            self.current_pose = msg.poses[0]
            self.rover_position = np.array([
                self.current_pose.position.x,
                self.current_pose.position.y,
                self.current_pose.position.z
            ], dtype=np.float32)


    def lidar_callback(self, msg):
        try:
            lidar_data = np.array(msg.ranges, dtype=np.float32)
        except Exception as e:
            print(f"Error converting LIDAR data: {e}")
            return

        if np.any(np.isnan(lidar_data)):
            print(f"WARNING: {np.sum(np.isnan(lidar_data))} NaN values in lidar")

        inf_mask = np.isinf(lidar_data)
        if np.any(inf_mask):
            lidar_data[inf_mask] = self.max_lidar_range

        invalid_mask = np.logical_or(np.isnan(lidar_data), lidar_data < 0)
        if np.any(invalid_mask):
            lidar_data[invalid_mask] = self.max_lidar_range

        lidar_data = np.clip(lidar_data, 0, self.max_lidar_range)

        if self.lidar_points * (len(lidar_data) // self.lidar_points) == 0:
            print(f"ERROR: Not enough LIDAR points. Got {len(lidar_data)}")
            return

        try:
            segment_size = len(lidar_data) // self.lidar_points
            reshaped = lidar_data[:segment_size * self.lidar_points].reshape(
                self.lidar_points, segment_size)
            self.lidar_data = np.min(reshaped, axis=1)

            if (len(self.lidar_data) != self.lidar_points or
                    np.any(np.isnan(self.lidar_data)) or
                    np.any(np.isinf(self.lidar_data))):
                print("ERROR: Downsampled lidar invalid")
                return
        except Exception as e:
            print(f"Lidar downsampling error: {e}")
            return

        self._received_scan = True
        self.lidar_timeout_count = 0


    def imu_callback(self, msg):
        try:
            quat = np.array([msg.orientation.w, msg.orientation.x,
                             msg.orientation.y, msg.orientation.z])
            norm = np.linalg.norm(quat)
            if norm == 0:
                raise ValueError("Zero-length quaternion")
            roll, pitch, yaw = quat2euler(quat / norm, axes='sxyz')
            self.current_pitch = pitch
            self.current_roll  = roll
            self.current_yaw   = yaw
        except Exception as e:
            self.node.get_logger().error(f"IMU callback error: {e}")


    def odom_callback(self, msg):
        self.current_linear_velocity  = msg.twist.twist.linear.x
        self.current_angular_velocity = msg.twist.twist.angular.z


    def _check_robot_connection(self, timeout):
        start_time = time.time()
        while not self._received_scan:
            rclpy.spin_once(self.node, timeout_sec=0.1)
            if time.time() - start_time > timeout:
                return False
        return True
