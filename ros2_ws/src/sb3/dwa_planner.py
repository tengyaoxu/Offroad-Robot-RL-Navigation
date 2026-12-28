# Research snapshot for off-road navigation, based on jackvice/RoboTerrain.
# Local project version; see UPSTREAM.md for attribution and changes.
"""
DWA (Dynamic Window Approach) local path planner for differential-drive robots.

Pure Python / numpy implementation with no ROS dependencies.
Enhanced with global path (waypoint) following and adaptive sampling.

When waypoints are provided via set_waypoints(), DWA follows the global
path.  Otherwise it falls back to direct goal-seeking behaviour.
"""

import numpy as np
import math
from dataclasses import dataclass, field


@dataclass
class DWAPlannerConfig:
    # Kinematic limits
    max_speed: float = 1.0
    min_speed: float = -0.3
    max_yaw_rate: float = 7.0
    max_accel: float = 5.0
    max_dyaw_rate: float = 4.0

    # Prediction
    dt: float = 0.1
    predict_time: float = 2.0

    # Sampling
    v_samples: int = 11
    w_samples: int = 21

    # Cost weights
    heading_weight: float = 0.6
    clearance_weight: float = 0.8
    velocity_weight: float = 0.3
    path_weight: float = 0.4          # global-path alignment

    # Geometry
    robot_radius: float = 0.35
    lidar_max_range: float = 12.0
    goal_distance_threshold: float = 0.5
    waypoint_reach_dist: float = 0.5  # advance to next waypoint within this

    # Adaptive
    obstacle_slow_dist: float = 1.5   # slow down when obstacles closer than this
    obstacle_slow_speed: float = 0.3  # max speed near obstacles


class DWAPlanner:
    def __init__(self, config=None):
        self.cfg = config if config is not None else DWAPlannerConfig()
        self._waypoints = []           # list of (x, y) world coords
        self._target_xy = (0.0, 0.0)
        self._wp_index = 0

    # ------------------------------------------------------------------
    # Waypoint interface
    # ------------------------------------------------------------------

    def set_waypoints(self, waypoints):
        """Feed a global path (list of (x,y) world coords) to follow."""
        self._waypoints = waypoints if waypoints else []
        self._wp_index = 0

    def update_waypoints(self, waypoints):
        """Replace waypoints while preserving the current progress index."""
        self._waypoints = waypoints if waypoints else []

    def _current_waypoint(self, pose_xy):
        """Advance past waypoints within reach and return the active
        target waypoint.  Returns (x, y) or None if the path is exhausted."""
        if not self._waypoints:
            return None

        px, py = pose_xy
        while self._wp_index < len(self._waypoints):
            wx, wy = self._waypoints[self._wp_index]
            if math.hypot(wx - px, wy - py) < self.cfg.waypoint_reach_dist:
                self._wp_index += 1
            else:
                return (wx, wy)

        return None  # all waypoints visited

    # ------------------------------------------------------------------
    # plan()
    # ------------------------------------------------------------------

    def plan(self, pose_xy, yaw, velocity, lidar_data, target_info):
        """
        Compute the best (v, w) velocity command.

        Args:
            pose_xy:     (x, y) current position
            yaw:         current yaw [rad]
            velocity:    (v_curr, w_curr)
            lidar_data:  numpy array of N range readings [m]; inf/nan = no hit
            target_info: (distance, relative_angle) to the FINAL goal

        Returns:
            (best_v, best_w) — linear and angular velocity; (0, 0) at goal.
        """
        target_dist, target_angle = target_info

        if target_dist < self.cfg.goal_distance_threshold:
            return 0.0, 0.0

        # Determine the immediate heading target: waypoint > final goal
        wp = self._current_waypoint(pose_xy)
        if wp is not None:
            target_heading = math.atan2(wp[1] - pose_xy[1], wp[0] - pose_xy[0])
            self._target_xy = wp
        else:
            target_heading = yaw + target_angle
            self._target_xy = (
                pose_xy[0] + target_dist * math.cos(target_heading),
                pose_xy[1] + target_dist * math.sin(target_heading),
            )

        obstacle_pts = self._lidar_to_world(pose_xy, yaw, lidar_data)
        min_obs_dist = self._min_obstacle_distance(obstacle_pts, pose_xy)

        v_curr, w_curr = velocity

        # Dynamic window (kinematic constraints)
        v_min = max(self.cfg.min_speed, v_curr - self.cfg.max_accel * self.cfg.dt)
        v_max = min(self.cfg.max_speed, v_curr + self.cfg.max_accel * self.cfg.dt)
        w_min = max(-self.cfg.max_yaw_rate, w_curr - self.cfg.max_dyaw_rate * self.cfg.dt)
        w_max = min(self.cfg.max_yaw_rate, w_curr + self.cfg.max_dyaw_rate * self.cfg.dt)

        # Adaptive sampling: more samples in cluttered scenes, coarser in open
        v_n, w_n = self._adaptive_sample_counts(min_obs_dist)

        v_samples = np.linspace(v_min, v_max, v_n)
        w_samples = np.linspace(w_min, w_max, w_n)

        best_cost = -float('inf')
        best_v = 0.0
        best_w = 0.0

        for v in v_samples:
            for w in w_samples:
                cost = self._evaluate(v, w, pose_xy, yaw, obstacle_pts, min_obs_dist)
                if cost > best_cost:
                    best_cost = cost
                    best_v = v
                    best_w = w

        if best_cost == -float('inf'):
            return 0.0, 0.0

        return float(best_v), float(best_w)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _min_obstacle_distance(obstacle_pts, pose_xy):
        if len(obstacle_pts) == 0:
            return float('inf')
        dists = np.sqrt((obstacle_pts[:, 0] - pose_xy[0]) ** 2 +
                        (obstacle_pts[:, 1] - pose_xy[1]) ** 2)
        return float(np.min(dists))

    def _adaptive_sample_counts(self, min_obs_dist):
        """Use fewer samples when far from obstacles."""
        if min_obs_dist > 3.0:
            return self.cfg.v_samples, self.cfg.w_samples // 2 + 1
        elif min_obs_dist > 1.0:
            return self.cfg.v_samples, self.cfg.w_samples
        else:
            return self.cfg.v_samples + 2, self.cfg.w_samples + 4

    def _lidar_to_world(self, pose_xy, yaw, lidar_data):
        n = len(lidar_data)
        angles = np.linspace(-math.pi, math.pi, n, endpoint=False) + yaw
        valid = np.isfinite(lidar_data) & (lidar_data < self.cfg.lidar_max_range - 0.01)
        if not np.any(valid):
            return np.empty((0, 2))
        r = lidar_data[valid]
        a = angles[valid]
        px = pose_xy[0] + r * np.cos(a)
        py = pose_xy[1] + r * np.sin(a)
        return np.column_stack((px, py))

    def _evaluate(self, v, w, pose_xy, yaw, obstacle_pts, min_obs_dist):
        cfg = self.cfg
        steps = max(1, int(cfg.predict_time / cfg.dt))
        x, y = pose_xy
        theta = yaw
        min_clearance = min_obs_dist
        collided = False

        for _ in range(steps):
            x += v * math.cos(theta) * cfg.dt
            y += v * math.sin(theta) * cfg.dt
            theta += w * cfg.dt

            if len(obstacle_pts) > 0:
                dists = np.sqrt((obstacle_pts[:, 0] - x) ** 2 +
                                (obstacle_pts[:, 1] - y) ** 2)
                clearance = float(np.min(dists))
                if clearance < min_clearance:
                    min_clearance = clearance
                if clearance < cfg.robot_radius:
                    collided = True
                    break
            else:
                min_clearance = min(min_clearance, cfg.lidar_max_range)

        if collided:
            return -float('inf')

        heading_cost = self._heading_cost(x, y, theta)
        clearance_cost = min(min_clearance / cfg.lidar_max_range, 1.0)

        # Velocity cost penalises low speeds and backward motion
        if v >= 0:
            velocity_cost = v / cfg.max_speed
        else:
            velocity_cost = 0.5 * v / cfg.max_speed  # discourage reversing

        # Slow down near obstacles
        if min_clearance < cfg.obstacle_slow_dist and v > cfg.obstacle_slow_speed:
            velocity_cost -= (v - cfg.obstacle_slow_speed) / cfg.max_speed

        # Path alignment cost (0 when robot is on the global path)
        path_cost = self._path_cost(x, y)

        total = (cfg.heading_weight * heading_cost +
                 cfg.clearance_weight * clearance_cost +
                 cfg.velocity_weight * velocity_cost +
                 cfg.path_weight * path_cost)
        return total

    def _heading_cost(self, final_x, final_y, final_theta):
        tx, ty = self._target_xy
        desired_dir = math.atan2(ty - final_y, tx - final_x)
        error = abs(math.atan2(math.sin(desired_dir - final_theta),
                               math.cos(desired_dir - final_theta)))
        return 1.0 - error / math.pi

    def _path_cost(self, x, y):
        """Distance from (x,y) to the nearest segment on the global path.
        Returns 1.0 when exactly on the path, decreasing toward 0 when far."""
        if not self._waypoints or len(self._waypoints) < 2:
            return 1.0  # no path → no penalty

        min_dist = float('inf')
        for i in range(len(self._waypoints) - 1):
            ax, ay = self._waypoints[i]
            bx, by = self._waypoints[i + 1]
            d = _point_to_segment_dist(x, y, ax, ay, bx, by)
            if d < min_dist:
                min_dist = d

        # Scale: 0 m → 1.0, >3 m → ~0
        return max(0.0, 1.0 - min_dist / 3.0)


def _point_to_segment_dist(px, py, ax, ay, bx, by):
    """Shortest distance from point P to segment AB."""
    abx = bx - ax
    aby = by - ay
    if abx == 0.0 and aby == 0.0:
        return math.hypot(px - ax, py - ay)

    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / (abx * abx + aby * aby)))
    proj_x = ax + t * abx
    proj_y = ay + t * aby
    return math.hypot(px - proj_x, py - proj_y)
