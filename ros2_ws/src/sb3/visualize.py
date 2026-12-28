# Research snapshot for off-road navigation, based on jackvice/RoboTerrain.
# Local project version; see UPSTREAM.md for attribution and changes.
import argparse
import time
import os
import re
import math
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3D projection

from geometry_msgs.msg import Twist
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from environments.rover_env_test5 import RoverEnv
# 选择test5版本，加入轨迹记录功能，加载libignition-gazebo-marker-system.so插件，记录每一步的轨迹数据，便于后续分析和可视化。


# ── Trajectory recording (now in 3D) ─────────────────────────────────────

@dataclass
class TrajectorySegment:
    """Recorded trajectory for one goal attempt (3D positions)."""
    goal_x: float
    goal_y: float
    success: bool
    start_pos: Tuple[float, float, float]   # (x, y, z)
    end_pos: Tuple[float, float, float]     # (x, y, z)
    steps: int
    positions: List[Tuple[float, float, float]] = field(default_factory=list)  # (x, y, z)


trajectories: List[TrajectorySegment] = []
_current_segment: TrajectorySegment = None


def record_step(x: float, y: float, z: float):
    """Append current 3D position to the active trajectory segment."""
    if _current_segment is not None:
        _current_segment.positions.append((x, y, z))


def start_segment(goal_x: float, goal_y: float, start_x: float, start_y: float, start_z: float):
    """Begin recording a new trajectory segment."""
    global _current_segment
    _current_segment = TrajectorySegment(
        goal_x=goal_x, goal_y=goal_y, success=False,
        start_pos=(start_x, start_y, start_z),
        end_pos=(start_x, start_y, start_z),
        steps=0, positions=[(start_x, start_y, start_z)],
    )


def finish_segment(success: bool, end_x: float, end_y: float, end_z: float, steps: int):
    """Finalise the active segment and add it to the global list."""
    global _current_segment
    if _current_segment is not None:
        _current_segment.success = success
        _current_segment.end_pos = (end_x, end_y, end_z)
        _current_segment.steps = steps
        trajectories.append(_current_segment)
        _current_segment = None


def plot_trajectories(world_name: str):
    """Plot all recorded trajectory segments in a 3D view with ground projection."""
    if not trajectories:
        print("No trajectory data to plot.")
        return

    # Collect all positions to compute bounds
    all_pts = np.vstack([seg.positions for seg in trajectories if len(seg.positions) >= 2])
    if len(all_pts) < 2:
        print("Not enough trajectory points to plot.")
        return

    x_all, y_all, z_all = all_pts[:, 0], all_pts[:, 1], all_pts[:, 2]
    z_min = z_all.min()
    z_max = z_all.max()
    z_range = max(z_max - z_min, 0.5)  # avoid zero-range
    z_pad = z_range * 0.15

    # Map bounds (matches RoverEnv.too_far_away_*)
    bounds = {'inspect': (-18, 18, -18, 18),
              'maze':    (-30, 30, -30, 30),
              'island':  (-20, 10, -20, 20)}
    bx_lo, bx_hi, by_lo, by_hi = bounds.get(world_name, (-20, 20, -20, 20))

    # ── Build figure with 3D + 2D height-coloured subplots ──
    fig = plt.figure(figsize=(16, 7))
    colours = plt.cm.tab10.colors

    # ─── 3D subplot ─────────────────────────────────────────────────
    ax3d = fig.add_subplot(1, 2, 1, projection='3d')
    ax3d.set_title(f'{world_name} — 3D Rover Trajectory', fontsize=13)
    ax3d.set_xlabel('X (m)')
    ax3d.set_ylabel('Y (m)')
    ax3d.set_zlabel('Z (m) — terrain height')
    ax3d.set_xlim(bx_lo - 1, bx_hi + 1)
    ax3d.set_ylim(by_lo - 1, by_hi + 1)
    ax3d.set_zlim(z_min - z_pad, z_max + z_pad)

    # Ground grid
    ground_z = z_min - z_pad * 0.3
    x_ground = np.linspace(bx_lo - 1, bx_hi + 1, 12)
    y_ground = np.linspace(by_lo - 1, by_hi + 1, 12)
    Xg, Yg = np.meshgrid(x_ground, y_ground)
    Zg = np.full_like(Xg, ground_z)
    ax3d.plot_wireframe(Xg, Yg, Zg, color='lightgray', alpha=0.3, linewidth=0.5)

    for i, seg in enumerate(trajectories):
        if len(seg.positions) < 2:
            continue
        pts = np.array(seg.positions)
        c = colours[i % len(colours)]
        n = len(pts)

        # 3D trajectory line with direction gradient
        for j in range(n - 1):
            alpha = 0.3 + 0.7 * (j / max(n - 1, 1))
            ax3d.plot(pts[j:j+2, 0], pts[j:j+2, 1], pts[j:j+2, 2],
                      color=c, alpha=alpha, linewidth=1.5)

        # Ground projection (shadow)
        ax3d.plot(pts[:, 0], pts[:, 1], [ground_z] * n,
                  color=c, alpha=0.2, linewidth=1.0, linestyle='--')

        # Drop lines from path to ground
        step = max(n // 40, 1)
        for j in range(0, n, step):
            ax3d.plot([pts[j, 0], pts[j, 0]], [pts[j, 1], pts[j, 1]],
                      [pts[j, 2], ground_z],
                      color=c, alpha=0.07, linewidth=0.4)

        # Start marker
        sx, sy, sz = seg.start_pos
        ax3d.scatter([sx], [sy], [sz], marker='^', color=c, s=120,
                     edgecolors='black', linewidths=0.8, zorder=10,
                     label=f'Seg {i+1} start' if i == 0 else '')

        # Goal marker
        goal_marker = 'o' if seg.success else 'x'
        goal_color = 'green' if seg.success else 'red'
        gx, gy = seg.goal_x, seg.goal_y
        # Goal z = terrain height at final position (best estimate)
        gz = seg.end_pos[2]
        ax3d.scatter([gx], [gy], [gz], marker=goal_marker, color=goal_color,
                     s=150 if seg.success else 100, edgecolors='black',
                     linewidths=1.5, zorder=10,
                     label=f'Goal {i+1} {"✓" if seg.success else "✗"}')

        # Goal drop line
        ax3d.plot([gx, gx], [gy, gy], [gz, ground_z],
                  color=goal_color, alpha=0.25, linewidth=0.8, linestyle=':')

        # Failed end marker
        if not seg.success:
            ex, ey, ez = seg.end_pos
            ax3d.scatter([ex], [ey], [ez], marker='o', color='orange', s=80,
                         edgecolors='black', linewidths=0.8, zorder=9,
                         label=f'Seg {i+1} end' if i == 0 else '')

    ax3d.legend(fontsize=8, loc='upper right')
    ax3d.view_init(elev=25, azim=-60)  # good default viewpoint

    # ─── 2D height-colour subplot ────────────────────────────────────
    ax2d = fig.add_subplot(1, 2, 2)
    ax2d.set_aspect('equal')
    ax2d.set_title(f'{world_name} — Trajectory (color = terrain height)', fontsize=13)
    ax2d.set_xlabel('X (m)')
    ax2d.set_ylabel('Y (m)')
    ax2d.grid(True, alpha=0.3)
    ax2d.set_xlim(bx_lo - 1, bx_hi + 1)
    ax2d.set_ylim(by_lo - 1, by_hi + 1)

    # Map boundary
    ax2d.add_patch(plt.Rectangle((bx_lo, by_lo), bx_hi - bx_lo, by_hi - by_lo,
                                 fill=True, facecolor='#f0f0f0', edgecolor='#888888',
                                 linestyle='--', linewidth=1, zorder=0))
    if world_name == 'inspect':
        ax2d.add_patch(plt.Rectangle((-2, -2), 2, 2,
                                     fill=True, facecolor='#d0f0d0', edgecolor='green',
                                     alpha=0.3, linewidth=1, zorder=1))
        ax2d.text(-1, -1, 'spawn zone', fontsize=8, color='green', ha='center', alpha=0.6)

    for i, seg in enumerate(trajectories):
        if len(seg.positions) < 2:
            continue
        pts = np.array(seg.positions)
        n = len(pts)

        # Scatter each point coloured by height
        sc = ax2d.scatter(pts[:, 0], pts[:, 1], c=pts[:, 2],
                          cmap='viridis', s=4, alpha=0.8, zorder=5)
        # Connecting line (grey, thin)
        ax2d.plot(pts[:, 0], pts[:, 1], color='gray', alpha=0.3, linewidth=0.8, zorder=4)

        # Start marker
        ax2d.scatter(*seg.start_pos[:2], marker='^', color=colours[i % len(colours)],
                     s=120, edgecolors='black', linewidths=0.8, zorder=10)

        # Goal marker
        goal_color = 'green' if seg.success else 'red'
        goal_marker = 'o' if seg.success else 'X'
        ax2d.scatter(seg.goal_x, seg.goal_y, marker=goal_marker, color=goal_color,
                     s=150 if seg.success else 100, edgecolors='black',
                     linewidths=1.5, zorder=10)

        if not seg.success:
            ax2d.scatter(*seg.end_pos[:2], marker='o', color='orange', s=80,
                         edgecolors='black', linewidths=0.8, zorder=9)

    cbar = plt.colorbar(sc, ax=ax2d, shrink=0.7, pad=0.02)
    cbar.set_label('Terrain height Z (m)')

    plt.tight_layout()
    plt.show(block=True)


# ── Environment & helpers ─────────────────────────────────────────────────

def make_env(world_name):
    def _init():
        env = RoverEnv(world_n=world_name)
        env = Monitor(env)
        return env
    return _init


def parse_args():
    parser = argparse.ArgumentParser(description='Visualize trained model in Gazebo')
    parser.add_argument('--world', type=str, default=None,
                        choices=['inspect', 'maze', 'island'],
                        help='Gazebo world (auto-detected from checkpoint name if not set)')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (.zip), e.g. checkpoints/sac_inspect_xxx_100000_steps.zip')
    parser.add_argument('--goal', type=float, nargs='+', action='append', default=[],
                        metavar=('X', 'Y'),
                        help='Goal coordinate, optionally with record flag: '
                             '--goal 3 4 (record), --goal 3 4 1 (record), '
                             '--goal 3 4 0 (no record). Can be used multiple times.')
    parser.add_argument('--start-x', type=float, default=None,
                        help='Start X (random if not set)')
    parser.add_argument('--start-y', type=float, default=None,
                        help='Start Y (random if not set)')
    parser.add_argument('--delay', type=float, default=0.05,
                        help='Delay between steps (s) for visualization')
    parser.add_argument('--plot', action='store_true', default=True,
                        help='Show trajectory plot after run (default: on)')
    parser.add_argument('--no-plot', action='store_false', dest='plot',
                        help='Disable trajectory plot')
    parser.add_argument('--algo', type=str, default='auto',
                        choices=['ppo', 'sac', 'auto'],
                        help='Algorithm used to train the checkpoint (ppo, sac, or auto-detect)')
    return parser.parse_args()


def set_goal(raw_env, goal_x, goal_y):
    """Set the target goal for the rover."""
    raw_env.target_positions_x = goal_x
    raw_env.target_positions_y = goal_y
    raw_env.previous_distance = None


def stop_rover(raw_env):
    """Publish zero velocity to stop the rover."""
    stop_msg = Twist()
    stop_msg.linear.x = 0.0
    stop_msg.angular.z = 0.0
    raw_env.publisher.publish(stop_msg)


def navigate_to_goal(model, env, raw_env, obs, goal_x, goal_y, delay, record=True, max_steps=5000):
    """
    Navigate from current position to goal.
    obs: current observation (from reset or previous navigation)
    record: if True, record trajectory breadcrumbs for later plotting
    Returns (obs, success): obs for next use, success=True if goal reached
    """
    set_goal(raw_env, goal_x, goal_y)

    # Sync Gazebo breadcrumbs with Python-level record flag
    raw_env.breadcrumbs_enabled = record

    start_x = raw_env.current_pose.position.x
    start_y = raw_env.current_pose.position.y
    start_z = raw_env.current_pose.position.z
    if record:
        start_segment(goal_x, goal_y, start_x, start_y, start_z)

    breadcrumb = "📝" if record else "🏃"
    print(f"\n>>> {breadcrumb} Navigating to goal ({goal_x:.2f}, {goal_y:.2f}) "
          f"{'(record)' if record else '(no record)'}")
    print(f"{'Step':>5}  {'Pos X':>7}  {'Pos Y':>7}  {'Dist':>7}  {'Angle':>6}  {'Speed':>6}")
    print("-" * 55)

    for step in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)

        # Record position at every step (x, y, z) — only if breadcrumbs enabled
        if record:
            record_step(raw_env.current_pose.position.x, raw_env.current_pose.position.y, raw_env.current_pose.position.z)

        # Check if the env auto-generated a new target (meaning goal was reached)
        env_target_x = raw_env.target_positions_x
        env_target_y = raw_env.target_positions_y
        goal_was_reached = (env_target_x != goal_x or env_target_y != goal_y)

        if step % 50 == 0 or goal_was_reached:
            dist, angle = raw_env.get_target_info()
            angle_deg = math.degrees(angle)
            print(f"{step:5d}  "
                  f"{raw_env.current_pose.position.x:7.2f}  "
                  f"{raw_env.current_pose.position.y:7.2f}  "
                  f"{dist:7.3f}  {angle_deg:6.1f}°  "
                  f"{raw_env.last_speed:6.2f}")

        if goal_was_reached:
            print(f">>> Goal ({goal_x:.2f}, {goal_y:.2f}) reached! "
                  f"Position: ({raw_env.current_pose.position.x:.2f}, {raw_env.current_pose.position.y:.2f})")
            if record:
                finish_segment(True, raw_env.current_pose.position.x, raw_env.current_pose.position.y, raw_env.current_pose.position.z, step + 1)
            stop_rover(raw_env)
            time.sleep(0.5)  # wait for stop command to take effect
            return obs, True

        if done:
            print(f">>> Episode ended (step {step + 1}), resetting...")
            if record:
                finish_segment(False, raw_env.current_pose.position.x, raw_env.current_pose.position.y, raw_env.current_pose.position.z, step + 1)
            obs = env.reset()
            return obs, False

        time.sleep(delay)

    print(f">>> Max steps ({max_steps}) reached")
    if record:
        finish_segment(False, raw_env.current_pose.position.x, raw_env.current_pose.position.y, raw_env.current_pose.position.z, max_steps)
    obs = env.reset()
    return obs, False


def main():
    args = parse_args()

    # ── Auto-detect world from checkpoint filename ─────────────────────
    ckpt_dir = os.path.dirname(args.checkpoint)
    ckpt_name = os.path.basename(args.checkpoint)
    ckpt_stem = ckpt_name[:-4] if ckpt_name.endswith('.zip') else ckpt_name

    if args.world is None:
        # Filename pattern: {algo}_{world}_{timestamp}_{steps}_steps.zip
        parts = ckpt_stem.split('_')
        known = {'inspect', 'maze', 'island', 'rubicon'}
        detected = None
        for p in parts:
            if p in known:
                detected = p
                break
        if detected:
            args.world = detected
            print(f"Auto-detected world '{detected}' from checkpoint name")
        else:
            args.world = 'inspect'  # safe fallback
            print(f"Warning: could not detect world from checkpoint, falling back to '{args.world}'")

    env = DummyVecEnv([make_env(args.world)])

    # ── Detect algorithm ───────────────────────────────────────────────
    if args.algo == 'auto':
        # Auto-detect from filename prefix
        if ckpt_stem.startswith('sac_'):
            algo = 'sac'
        elif ckpt_stem.startswith('ppo_'):
            algo = 'ppo'
        else:
            # Fallback: try to read from zip metadata
            import zipfile, io, torch
            with zipfile.ZipFile(args.checkpoint, 'r') as zf:
                data = torch.load(io.BytesIO(zf.read('data')), map_location='cpu',
                                  weights_only=False)
            algo_cls_name = data.get('__class__', '')
            if 'SAC' in algo_cls_name:
                algo = 'sac'
            elif 'PPO' in algo_cls_name:
                algo = 'ppo'
            else:
                raise ValueError(f"Cannot auto-detect algorithm for {ckpt_name}. "
                                 f"Use --algo ppo or --algo sac.")
    else:
        algo = args.algo

    print(f"Detected algorithm: {algo.upper()}")

    # ── Load model ─────────────────────────────────────────────────────
    if algo == 'sac':
        model = SAC.load(args.checkpoint, env=env)
    else:
        model = PPO.load(args.checkpoint, env=env)

    # ── Load VecNormalize stats ────────────────────────────────────────
    # SAC: {base}_{steps}_steps_normalize.pkl
    # PPO: {base}_vecnormalize_{steps}_steps.pkl
    match = re.match(r'(.+)_(\d+_steps)$', ckpt_stem)
    if match:
        if algo == 'sac':
            normalize_path = os.path.join(ckpt_dir, f'{match.group(1)}_{match.group(2)}_normalize.pkl')
        else:
            normalize_path = os.path.join(ckpt_dir, f'{match.group(1)}_vecnormalize_{match.group(2)}.pkl')

        if os.path.exists(normalize_path):
            env = VecNormalize.load(normalize_path, env)
            env.training = False
            env.norm_reward = False
            print(f"Loaded VecNormalize stats from {normalize_path}")
        else:
            print(f"Warning: VecNormalize stats not found at {normalize_path}")
    else:
        print("Warning: Could not parse checkpoint name for VecNormalize lookup")

    raw_env = env.envs[0].env  # DummyVecEnv → Monitor → RoverEnv

    # Set start position if specified
    if args.start_x is not None and args.start_y is not None:
        print(f"Start position: ({args.start_x}, {args.start_y})")
        raw_env.rand_x_range = (args.start_x, args.start_x)
        raw_env.rand_y_range = (args.start_y, args.start_y)

    # Initial reset: place rover in the world and wait
    print("\nSpawning rover...")
    obs = env.reset()
    stop_rover(raw_env)
    print(f"Rover ready at position ({raw_env.current_pose.position.x:.2f}, {raw_env.current_pose.position.y:.2f})")

    # Process command-line goals
    for entry in args.goal:
        gx, gy = entry[0], entry[1]
        rec = bool(int(entry[2])) if len(entry) >= 3 else True  # default: record
        obs, success = navigate_to_goal(model, env, raw_env, obs, gx, gy, args.delay, record=rec)
        if not success:
            print("Navigation failed, rover has been reset to a new position")

    # Interactive mode
    print("\n" + "=" * 50)
    print("Interactive goal navigation")
    print("Enter a goal coordinate, or 'q' to quit")
    print("  p          — show trajectory plot (non-blocking)")
    print("  t          — print trajectory summary")
    print("  c          — clear all recorded breadcrumbs")
    print(f"Current position: ({raw_env.current_pose.position.x:.2f}, {raw_env.current_pose.position.y:.2f})")
    print("Format: x y [0|1]  (e.g., '5 5' or '5 5 1' = record, '5 5 0' = no breadcrumb)")
    print("=" * 50)

    while True:
        try:
            cmd = input("\nEnter goal (x y [0|1]) or q: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if cmd.lower() in ('q', 'quit', 'exit', ''):
            break

        if cmd.lower() == 'p':
            plot_trajectories(args.world)
            continue

        if cmd.lower() == 't':
            if not trajectories:
                print("No trajectories recorded yet.")
            else:
                for i, seg in enumerate(trajectories):
                    status = '✓' if seg.success else '✗'
                    print(f"  Seg {i + 1}: goal ({seg.goal_x:.2f}, {seg.goal_y:.2f}) "
                          f"→ {status} after {seg.steps} steps, "
                          f"{len(seg.positions)} points recorded")
            continue

        if cmd.lower() == 'c':
            count = len(trajectories)
            trajectories.clear()
            print(f"Cleared {count} breadcrumb segment(s).")
            continue

        parts = cmd.split()
        if len(parts) < 2 or len(parts) > 3:
            print("Invalid format. Use: x y [0|1]  (e.g., '5 5', '5 5 0', '5 5 1')")
            continue

        try:
            gx, gy = float(parts[0]), float(parts[1])
            rec = bool(int(parts[2])) if len(parts) >= 3 else True  # default: record
        except ValueError:
            print("Invalid numbers. Use: x y [0|1]  (e.g., '3.0 4.5 0')")
            continue

        obs, success = navigate_to_goal(model, env, raw_env, obs, gx, gy, args.delay, record=rec)
        if success:
            print(f"Rover stopped at goal. Current position: ({raw_env.current_pose.position.x:.2f}, {raw_env.current_pose.position.y:.2f})")
        else:
            print("Navigation failed, rover has been reset to a new position")

    # Show trajectory plot on exit
    print("\nDone.")
    if args.plot and trajectories:
        print("Showing trajectory plot — close the window to exit.")
        plot_trajectories(args.world)
    env.close()


if __name__ == "__main__":
    main()
