# Research snapshot for off-road navigation, based on jackvice/RoboTerrain.
# Local project version; see UPSTREAM.md for attribution and changes.
# Publication copy: resolve ROS workspace relative to this file.
"""
DWA (+A*) Baseline Evaluation — Sequential Navigation Test
===========================================================
Evaluates the DWA classical planner on N consecutive random target points
in the Gazebo simulation environment.  The rover is NOT reset between
successful goals; after reaching a target, a new random target is assigned
at the current position.  Safety failures trigger a hard-reset (random
re-spawn).

When A* is enabled (default), builds an occupancy grid from accumulated
lidar scans, plans a global path periodically, and DWA tracks the
waypoints.  Pure DWA (--no-astar) is also supported as a stricter baseline.

Six metrics from the thesis (Section 5.1.2 / Table 5.2):
  SR  – Success Rate  (%)
  T   – Avg Arrival Time  (steps)
  L   – Avg Path Length  (m)
  PS  – Path Smoothness  [0, 1]
  SF  – Safety Event Frequency  (events / 1000 steps)
  CPS – Composite Performance Score  [0, 1]

Usage:
  python sb3_DWA.py
  python sb3_DWA.py --fixed
  python sb3_DWA.py --no-astar
"""

import argparse
import math
import os
import time
import numpy as np
from collections import OrderedDict

from dwa_planner import DWAPlanner, DWAPlannerConfig
from astar_planner import OccupancyGrid, astar_search
from environments.rover_env_test2 import RoverEnv

# ---------------------------------------------------------------------------
# Fixed navigation test target map (absolute coordinates, inspect world)
# Generated from a reference run with seed=42; covers ±15 m uniformly.
# ---------------------------------------------------------------------------
FIXED_GOALS = [
    (7.30, 2.07), (5.63, 7.98), (4.65, 2.44), (7.16, 7.37), (8.59, 2.13),
    (3.56, 3.19), (2.69, 8.16), (2.35, 13.23), (6.88, 9.88), (12.39, 10.81),
    (14.55, 6.09), (13.86, 0.47), (14.59, -4.49), (11.99, 0.87), (8.09, -2.85),
    (3.14, -4.14), (4.69, 0.98), (6.61, -4.35), (12.36, -2.76), (6.67, -1.05),
    (2.27, -3.98), (2.19, -8.72), (5.03, -12.59), (9.51, -9.74), (9.16, -3.87),
    (6.45, -8.96), (4.00, -4.06), (4.69, 1.44), (0.09, -2.19), (1.46, -7.62),
    (6.75, -4.36), (7.90, -9.50), (6.37, -14.69), (11.30, -11.69), (6.34, -13.52),
    (0.95, -13.52), (-3.34, -10.46), (-7.02, -7.67), (-1.15, -9.84), (1.76, -13.77),
    (-0.73, -8.46), (-5.11, -12.74), (-6.60, -7.54), (-9.19, -3.18), (-11.45, -8.65),
    (-7.96, -13.23), (-10.15, -7.33), (-8.72, -2.69), (-8.43, 2.41), (-5.82, -2.21),
]

# CPS weights — thesis Table 5.2
W = {"sr": 0.35, "time": 0.15, "path": 0.10, "ps": 0.15, "sf": 0.25}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_goal(raw_env, gx, gy):
    raw_env.target_positions_x = float(gx)
    raw_env.target_positions_y = float(gy)
    raw_env.previous_distance = None


def sample_target(target_range, rng):
    return rng.uniform(-target_range, target_range), rng.uniform(-target_range, target_range)


def delta_heading(h1, h0):
    return math.atan2(math.sin(h1 - h0), math.cos(h1 - h0))


def path_metrics(positions, headings):
    """Return (path_length_m, smoothness) from recorded trajectory."""
    if len(positions) < 2:
        return 0.0, 1.0
    length = 0.0
    for i in range(1, len(positions)):
        dx = positions[i][0] - positions[i - 1][0]
        dy = positions[i][1] - positions[i - 1][1]
        length += math.hypot(dx, dy)
    dh = [abs(delta_heading(headings[i], headings[i - 1]))
          for i in range(1, len(headings))]
    ps = 1.0 - np.mean(dh) / math.pi if dh else 1.0
    return length, ps


def compute_cps(sr_pct, t_avg, l_avg, ps, sf_total, t_max, l_max, sf_max):
    """Thesis Eq. (5.6).  All normalised components mapped to [0,1] (↑ = better)."""
    s = sr_pct / 100.0
    t = max(0.0, 1.0 - t_avg / t_max) if t_max > 0 else 0.0
    l = max(0.0, 1.0 - l_avg / l_max) if l_max > 0 else 0.0
    p = ps
    f = max(0.0, 1.0 - sf_total / sf_max) if sf_max > 0 else 1.0
    return (W["sr"] * s + W["time"] * t + W["path"] * l +
            W["ps"] * p + W["sf"] * f)


def world_file_path(world_name):
    """Return the SDF world file path for a given world name, or None."""
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    pkg_worlds = os.path.join(
        base, 'src/roverrobotics_ros2/roverrobotics_gazebo/worlds')
    mapping = {
        'inspect': 'inspection_simple.world',
        'island': 'island.sdf',
        'maze': 'maze.sdf',
        'rubicon': 'rubicon.sdf',
    }
    fname = mapping.get(world_name)
    if fname is None:
        return None
    path = os.path.join(pkg_worlds, fname)
    return path if os.path.isfile(path) else None


def _path_blocked(waypoints, occ_grid, wp_index, lookahead=3):
    """Check if upcoming waypoints are blocked by newly discovered obstacles."""
    if not waypoints:
        return True
    for i in range(wp_index, min(wp_index + lookahead, len(waypoints))):
        wx, wy = waypoints[i]
        gx, gy = occ_grid.world_to_grid(wx, wy)
        if gx is not None and occ_grid.is_occupied(gx, gy):
            return True
    return False


def target_info_from_pose(raw_env, px, py, yaw):
    """Compute (distance, relative_angle) to target from raw coordinates.
    Avoids relying on obs['target'] which may be stale after set_goal()."""
    tx = raw_env.target_positions_x
    ty = raw_env.target_positions_y
    dx = tx - px
    dy = ty - py
    dist = math.hypot(dx, dy)
    angle = math.atan2(math.sin(math.atan2(dy, dx) - yaw),
                       math.cos(math.atan2(dy, dx) - yaw))
    return dist, angle


def _val_or_na(v, fmt=".2f"):
    if isinstance(v, float) and math.isnan(v):
        return "N/A"
    return f"{v:{fmt}}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate DWA (+A*) on sequential random targets (PPO-compatible)")
    parser.add_argument("--world", default="inspect",
                        choices=["inspect", "maze", "island", "rubicon"])
    parser.add_argument("--goals", type=int, default=50,
                        help="Number of target points (default: 50)")
    parser.add_argument("--target-range", type=float, default=10.0,
                        help="± range for random target sampling (default: 10 m)")
    parser.add_argument("--max-steps", type=int, default=500,
                        help="Max steps per target before timeout (default: 500)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixed", action="store_true",
                        help="Use fixed test target map instead of random sampling")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Step delay for visualisation (s)")
    parser.add_argument("--no-astar", action="store_true",
                        help="Disable A* global planning (pure DWA baseline)")
    parser.add_argument("--replan-interval", type=int, default=30,
                        help="Steps between A* replans")
    parser.add_argument("--grid-resolution", type=float, default=0.2,
                        help="Occupancy grid resolution [m]")
    parser.add_argument("--inflation-radius", type=float, default=0.4,
                        help="Obstacle inflation radius [m]")
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)

    # -- banner --
    a_star_label = '+ A*' if not args.no_astar else '(pure)'
    print("=" * 62)
    print(f"  DWA {a_star_label}  Navigation Performance Evaluation")
    print("=" * 62)
    print(f"  world        : {args.world}")
    if args.fixed:
        print(f"  goals        : {len(FIXED_GOALS)} (fixed map)")
    else:
        print(f"  goals        : {args.goals} (random)")
    print(f"  target range : +/- {args.target_range} m")
    print(f"  max steps    : {args.max_steps}")
    print(f"  seed         : {args.seed}")
    if not args.no_astar:
        print(f"  replan every : {args.replan_interval} steps")
        print(f"  grid res     : {args.grid_resolution} m")
        print(f"  inflation    : {args.inflation_radius} m")
    print()

    # -- DWA planner config --
    config = DWAPlannerConfig(
        max_speed=1.0,
        min_speed=0.1,              # was 0.0 — prevent pure in-place turning
        max_yaw_rate=2.0,
        max_accel=3.0,
        max_dyaw_rate=2.0,
        predict_time=1.5,
        v_samples=11,
        w_samples=21,
        heading_weight=0.8,
        clearance_weight=0.4,
        velocity_weight=0.3,
        path_weight=0.2 if not args.no_astar else 0.0,
        robot_radius=0.35,
        obstacle_slow_dist=2.0,
        obstacle_slow_speed=0.5,
    )
    planner = DWAPlanner(config)

    # -- occupancy grid (for A*) --
    occ_grid = OccupancyGrid(
        x_min=-18.0, x_max=18.0,
        y_min=-18.0, y_max=18.0,
        resolution=args.grid_resolution,
    )
    if not args.no_astar:
        occ_grid.reset()
        wf_path = world_file_path(args.world)
        if wf_path:
            occ_grid.load_static_world(args.world, wf_path)

    # -- env --
    env = RoverEnv(world_n=args.world)
    raw_env = env
    env.direct_angular_control = True  # bypass PID → direct rad/s for DWA

    # -- initial spawn --
    print("\nSpawning rover …")
    obs, _ = env.reset()
    print(f"Rover at ({raw_env.current_pose.position.x:.2f}, "
          f"{raw_env.current_pose.position.y:.2f})\n")

    # -- evaluation state --
    successes = 0
    arrival_times = []                 # steps (successful goals only)
    path_lengths = []                  # m
    smoothnesses = []                  # PS

    safety = OrderedDict([
        ("flip", 0), ("stuck", 0), ("collision", 0), ("timeout", 0),
    ])
    total_steps = 0

    # -- determine target sequence --
    n_goals = len(FIXED_GOALS) if args.fixed else args.goals
    if args.fixed:
        print(f"  using fixed test map ({n_goals} targets)\n")

    # -- per-goal loop --
    for goal_idx in range(n_goals):
        # ---- set target ----
        if args.fixed:
            gx, gy = FIXED_GOALS[goal_idx]
        else:
            gx, gy = sample_target(args.target_range, rng)
        set_goal(raw_env, gx, gy)

        positions = []                 # (x, y) per step
        headings = []                  # yaw per step
        goal_steps = 0
        success = False
        fail_reason = None
        need_hard_reset = False

        # ---- A* state (fresh per goal) ----
        last_waypoints = []
        replan_counter = 0

        for _step in range(args.max_steps):
            # ---- snapshot pre-step state ----
            positions.append((raw_env.current_pose.position.x,
                              raw_env.current_pose.position.y))
            headings.append(raw_env.current_yaw)
            pre_roll = raw_env.current_roll
            pre_pitch = raw_env.current_pitch

            # ---- state from obs ----
            pose = obs['pose']
            yaw = float(obs['imu'][2])
            velocity = (float(obs['velocities'][0]), float(obs['velocities'][1]))
            lidar = obs['lidar']
            px, py = float(pose[0]), float(pose[1])

            # ---- compute target info from ground truth (avoid stale obs['target']) ----
            target_dist, target_angle = target_info_from_pose(raw_env, px, py, yaw)

            # ---- A* global planning ----
            if not args.no_astar:
                occ_grid.update_from_lidar(
                    (px, py), yaw, lidar, max_range=planner.cfg.lidar_max_range)

                need_replan = (
                    replan_counter <= 0
                    or len(last_waypoints) == 0
                    or _path_blocked(last_waypoints, occ_grid, planner._wp_index)
                )

                if need_replan:
                    occ_grid.inflate_obstacles(args.inflation_radius)
                    waypoints = astar_search(
                        occ_grid, px, py,
                        raw_env.target_positions_x, raw_env.target_positions_y)
                    if waypoints:
                        last_waypoints = waypoints
                        planner.set_waypoints(waypoints)
                        planner._wp_index = 0
                    else:
                        planner.set_waypoints([])
                    replan_counter = args.replan_interval
                else:
                    planner.update_waypoints(last_waypoints)
                replan_counter -= 1

            # ---- DWA local planning ----
            v_dwa, w_dwa = planner.plan(
                pose_xy=(px, py),
                yaw=yaw,
                velocity=velocity,
                lidar_data=lidar,
                target_info=(target_dist, target_angle),
            )

            # ---- env step ----
            # direct_angular_control=True → action[1] = angular velocity (rad/s)
            action = np.array([v_dwa, w_dwa], dtype=np.float32)
            obs, reward, done, truncated, info = env.step(action)
            total_steps += 1
            goal_steps += 1

            if args.delay > 0:
                time.sleep(args.delay)

            if not (done or truncated):
                continue

            # ---- episode ended: classify ----
            need_hard_reset = info.get('need_hard_reset', False)

            if need_hard_reset:
                # Hard reset → safety failure (flip / stuck / collision)
                if abs(pre_roll) > 1.57 or abs(pre_pitch) > 1.57:
                    reason = "flip"
                elif len(positions) >= 400:
                    recent = positions[-400:]
                    disp = math.hypot(recent[-1][0] - recent[0][0],
                                      recent[-1][1] - recent[0][1])
                    reason = "stuck" if disp < 0.001 else "collision"
                else:
                    reason = "collision"
                safety[reason] += 1
                fail_reason = reason
            else:
                # Soft reset → success or timeout
                dist = math.hypot(positions[-1][0] - gx,
                                  positions[-1][1] - gy)
                if dist < 0.7:
                    success = True
                    successes += 1
                    plen, ps = path_metrics(positions, headings)
                    path_lengths.append(plen)
                    smoothnesses.append(ps)
                    arrival_times.append(goal_steps)
                else:
                    safety["timeout"] += 1
                    fail_reason = "timeout"

            # Reset env for next goal (env handles soft vs hard reset internally)
            obs, _ = env.reset()
            break

        else:
            # For-loop exhausted → external timeout (no terminal condition triggered)
            safety["timeout"] += 1
            fail_reason = "timeout"

        # ---- per-goal progress ----
        if success:
            print(f"  [{goal_idx+1:2d}/{n_goals}] OK  "
                  f"steps={goal_steps:3d}  path={path_lengths[-1]:5.2f}m  "
                  f"PS={smoothnesses[-1]:.3f}  target=({gx:+.1f},{gy:+.1f})")
        else:
            print(f"  [{goal_idx+1:2d}/{n_goals}] FAIL ({fail_reason:14s})  "
                  f"steps={goal_steps:3d}  target=({gx:+.1f},{gy:+.1f})")

    # -------------------------------------------------------------------
    #  Metrics
    # -------------------------------------------------------------------
    sr_pct = successes / n_goals * 100.0
    t_avg = float(np.mean(arrival_times))   if arrival_times else float("nan")
    t_std = float(np.std(arrival_times))    if arrival_times else float("nan")
    l_avg = float(np.mean(path_lengths))    if path_lengths else float("nan")
    l_std = float(np.std(path_lengths))     if path_lengths else float("nan")
    ps_avg = float(np.mean(smoothnesses))   if smoothnesses else float("nan")
    ps_std = float(np.std(smoothnesses))    if smoothnesses else float("nan")

    sf_total_events = sum(safety.values())
    sf_total = sf_total_events / total_steps * 1000.0 if total_steps > 0 else 0.0
    sf_breakdown = {k: v / total_steps * 1000.0 if total_steps > 0 else 0.0
                    for k, v in safety.items()}

    # CPS — use observed maxima for normalisation (thesis Eq. 5.6)
    t_max_ref = max(arrival_times) if arrival_times else args.max_steps
    l_max_ref = max(path_lengths)  if path_lengths else 1.0
    sf_max_ref = max(sf_total, 0.001)
    cps = compute_cps(sr_pct,
                      t_avg if not math.isnan(t_avg) else args.max_steps,
                      l_avg if not math.isnan(l_avg) else l_max_ref,
                      ps_avg if not math.isnan(ps_avg) else 0.0,
                      sf_total,
                      t_max_ref, l_max_ref, sf_max_ref)

    # -------------------------------------------------------------------
    #  Report
    # -------------------------------------------------------------------
    print(f"\n{'=' * 62}")
    print(f"  DWA {a_star_label}  Evaluation Results")
    print(f"{'=' * 62}")
    print(f"  {'Success Rate (SR)':<30s} {sr_pct:>6.1f} %")
    print(f"  {'  successful / total':<30s} {successes:>5} / {n_goals}")
    print(f"  {'Avg Arrival Time (T)':<30s} {_val_or_na(t_avg):>8s} +/- {_val_or_na(t_std):>6s}  steps")
    print(f"  {'Avg Path Length (L)':<30s} {_val_or_na(l_avg):>8s} +/- {_val_or_na(l_std):>6s}  m")
    print(f"  {'Path Smoothness (PS)':<30s} {_val_or_na(ps_avg,'.3f'):>8s} +/- {_val_or_na(ps_std,'.3f')}")
    print(f"  {'Safety Event Freq (SF)':<30s} {sf_total:>6.3f}  / 1000 steps")
    print(f"  {'Composite Score (CPS)':<30s} {cps:>6.3f}")
    print()
    print(f"  Safety event breakdown               count    /1000 steps")
    print(f"  {'-' * 58}")
    for name, count in safety.items():
        print(f"    {name:<30s}  {count:>5d}     {sf_breakdown[name]:>8.3f}")
    print(f"    {'TOTAL':<30s}  {sf_total_events:>5d}     {sf_total:>8.3f}")
    print(f"\n  Total env steps: {total_steps}")

    # -- save results --
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.dirname(os.path.abspath(__file__))
    result_file = os.path.join(out_dir, f"dwa_eval_results_{ts}.txt")
    with open(result_file, "w") as f:
        f.write(f"DWA {a_star_label} Navigation Performance Evaluation\n{'=' * 62}\n")
        f.write(f"timestamp  : {ts}\n")
        f.write(f"world      : {args.world}\n")
        f.write(f"goals      : {n_goals}\n")
        f.write(f"max_steps  : {args.max_steps}\n")
        f.write(f"seed       : {args.seed}\n")
        f.write(f"no_astar   : {args.no_astar}\n\n")
        f.write(f"Success Rate (SR)       : {sr_pct:.1f} %\n")
        f.write(f"Avg Arrival Time (T)    : {_val_or_na(t_avg)} +/- {_val_or_na(t_std)} steps\n")
        f.write(f"Avg Path Length (L)     : {_val_or_na(l_avg)} +/- {_val_or_na(l_std)} m\n")
        f.write(f"Path Smoothness (PS)    : {_val_or_na(ps_avg,'.3f')} +/- {_val_or_na(ps_std,'.3f')}\n")
        f.write(f"Safety Event Freq (SF)  : {sf_total:.3f} /1000 steps\n")
        f.write(f"Composite Score (CPS)   : {cps:.3f}\n")
        f.write(f"\nSafety breakdown:\n")
        for name, count in safety.items():
            f.write(f"  {name}: {count}  ({sf_breakdown[name]:.3f} /1000)\n")
    print(f"\nResults saved to  {result_file}")

    env.close()


if __name__ == "__main__":
    main()
