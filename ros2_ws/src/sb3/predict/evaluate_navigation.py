#!/usr/bin/env python3
# Research snapshot for off-road navigation, based on jackvice/RoboTerrain.
# Local project version; see UPSTREAM.md for attribution and changes.
"""
Navigation Performance Evaluation — PPO Rover Navigation
========================================================
Evaluates a trained PPO policy on N consecutive random target points
in the inspect environment. The rover is NOT reset between successful
goals; after reaching a target, a new random target is assigned at the
current position.  Safety failures trigger a hard-reset (random re-spawn).

Six metrics from the thesis (Section 5.1.2 / Table 5.2):
  SR  – Success Rate  (%)
  T   – Avg Arrival Time  (steps)
  L   – Avg Path Length  (m)
  PS  – Path Smoothness  [0, 1]
  SF  – Safety Event Frequency  (events / 1000 steps)
  CPS – Composite Performance Score  [0, 1]

Usage:
  python evaluate_navigation.py --checkpoint <path_to_model_without_.zip>
"""

import argparse
import math
import os
import re
import time
import numpy as np
from collections import OrderedDict
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from environments.rover_env_test2 import RoverEnv

# ---------------------------------------------------------------------------
# CPS weights — thesis Table 5.2
# ---------------------------------------------------------------------------
W = {"sr": 0.35, "time": 0.15, "path": 0.10, "ps": 0.15, "sf": 0.25}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_env(world_name):
    def _init():
        env = RoverEnv(world_n=world_name)
        env = Monitor(env)
        return env
    return _init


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
    p = ps                                                      # already [0,1]
    f = max(0.0, 1.0 - sf_total / sf_max) if sf_max > 0 else 1.0
    return (W["sr"] * s + W["time"] * t + W["path"] * l +
            W["ps"] * p + W["sf"] * f)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate PPO navigation on sequential random targets")
    parser.add_argument("--checkpoint", required=True,
                        help="Model checkpoint path (without .zip)")
    parser.add_argument("--world", default="inspect",
                        choices=["inspect", "maze", "island"])
    parser.add_argument("--goals", type=int, default=50,
                        help="Number of target points (default: 50)")
    parser.add_argument("--target-range", type=float, default=10.0,
                        help="± range for random target sampling (default: 10 m)")
    parser.add_argument("--max-steps", type=int, default=500,
                        help="Max steps per target before timeout (default: 500)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Step delay for visualisation (s)")
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)

    # -- banner --
    print("=" * 62)
    print("  Navigation Performance Evaluation")
    print("=" * 62)
    print(f"  world        : {args.world}")
    print(f"  checkpoint   : {args.checkpoint}")
    print(f"  goals        : {args.goals}")
    print(f"  target range : +/- {args.target_range} m")
    print(f"  max steps    : {args.max_steps}")
    print(f"  seed         : {args.seed}")
    print()

    # -- env + model --
    env = DummyVecEnv([make_env(args.world)])
    model = PPO.load(args.checkpoint, env=env)

    # VecNormalize stats
    ckpt_dir = os.path.dirname(args.checkpoint)
    ckpt_name = os.path.basename(args.checkpoint)
    m = re.match(r"(.+)_(\d+_steps)$", ckpt_name)
    if m:
        vn_path = os.path.join(ckpt_dir, f"{m.group(1)}_vecnormalize_{m.group(2)}.pkl")
        if os.path.exists(vn_path):
            env = VecNormalize.load(vn_path, env)
            env.training = False
            env.norm_reward = False
            print(f"Loaded VecNormalize from {vn_path}")
        else:
            print("Warning: VecNormalize stats not found")
    else:
        print("Warning: cannot parse checkpoint name for VecNormalize")

    raw_env = env.envs[0].env          # DummyVecEnv → Monitor → RoverEnv

    # -- initial spawn --
    print("\nSpawning rover …")
    obs = env.reset()
    print(f"Rover at ({raw_env.current_pose.position.x:.2f}, "
          f"{raw_env.current_pose.position.y:.2f})\n")

    # -- evaluation state --
    successes = 0
    arrival_times = []                 # steps (successful goals only)
    path_lengths  = []                 # m
    smoothnesses  = []                 # PS

    safety = OrderedDict([
        ("flip", 0), ("stuck", 0), ("collision", 0), ("timeout", 0),
    ])
    total_steps = 0

    # -- per-goal loop --
    for goal_idx in range(args.goals):
        gx, gy = sample_target(args.target_range, rng)
        set_goal(raw_env, gx, gy)

        positions = []                 # (x, y) per step
        headings  = []                 # yaw per step
        goal_steps = 0
        success = False
        fail_reason = None

        for step in range(args.max_steps):
            # ---- snapshot pre-step state (for failure attribution) ----
            positions.append((raw_env.current_pose.position.x,
                              raw_env.current_pose.position.y))
            headings.append(raw_env.current_yaw)
            pre_roll  = raw_env.current_roll
            pre_pitch = raw_env.current_pitch

            # ---- step ----
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total_steps += 1
            goal_steps  += 1

            if args.delay > 0:
                time.sleep(args.delay)

            if not done[0]:
                continue

            # ---- episode ended ----
            # NOTE: DummyVecEnv auto-reset overwrites the step() info dict
            # with reset() info.  We distinguish hard vs soft reset by
            # checking whether the rover position jumped (hard teleport)
            # vs stayed in place (soft reset — goal reached or timeout).
            post_x = raw_env.current_pose.position.x
            post_y = raw_env.current_pose.position.y
            pos_jump = math.hypot(post_x - positions[-1][0],
                                  post_y - positions[-1][1]) > 1.5

            if pos_jump:
                # ----- hard reset → safety failure -----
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
                # ----- soft reset: success or timeout -----
                # positions[-1] is the pre-step snapshot, so the rover is
                # slightly *before* the goal line; use 0.7 m threshold to
                # account for one-step travel (~0.1 m at v_max).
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
            break                                 # exit step loop

        else:
            # for-loop exhausted → external timeout
            safety["timeout"] += 1
            fail_reason = "timeout"

        # ---- progress ----
        if success:
            print(f"  [{goal_idx+1:2d}/{args.goals}] OK  "
                  f"steps={goal_steps:3d}  path={path_lengths[-1]:5.2f}m  "
                  f"PS={smoothnesses[-1]:.3f}  target=({gx:+.1f},{gy:+.1f})")
        else:
            print(f"  [{goal_idx+1:2d}/{args.goals}] FAIL ({fail_reason:14s})  "
                  f"steps={goal_steps:3d}  target=({gx:+.1f},{gy:+.1f})")

    # -------------------------------------------------------------------
    #  Metrics
    # -------------------------------------------------------------------
    sr_pct  = successes / args.goals * 100.0
    t_avg   = float(np.mean(arrival_times))   if arrival_times else float("nan")
    t_std   = float(np.std(arrival_times))    if arrival_times else float("nan")
    l_avg   = float(np.mean(path_lengths))    if path_lengths  else float("nan")
    l_std   = float(np.std(path_lengths))     if path_lengths  else float("nan")
    ps_avg  = float(np.mean(smoothnesses))    if smoothnesses  else float("nan")
    ps_std  = float(np.std(smoothnesses))     if smoothnesses  else float("nan")

    sf_total_events = sum(safety.values())
    sf_total = sf_total_events / total_steps * 1000.0 if total_steps > 0 else 0.0
    sf_breakdown = {k: v / total_steps * 1000.0 if total_steps > 0 else 0.0
                    for k, v in safety.items()}

    # CPS — use observed maxima for normalisation (thesis Eq. 5.6)
    t_max_ref = max(arrival_times) if arrival_times else args.max_steps
    l_max_ref = max(path_lengths)  if path_lengths  else 1.0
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
    def _val(v, fmt=".2f"):
        return f"{v:{fmt}}" if not (isinstance(v, float) and math.isnan(v)) else "N/A"

    print(f"\n{'='*62}")
    print(f"  Evaluation Results")
    print(f"{'='*62}")
    print(f"  {'Success Rate (SR)':<30s} {sr_pct:>6.1f} %")
    print(f"  {'  successful / total':<30s} {successes:>5} / {args.goals}")
    print(f"  {'Avg Arrival Time (T)':<30s} {_val(t_avg):>8s} +/- {_val(t_std):>6s}  steps")
    print(f"  {'Avg Path Length (L)':<30s} {_val(l_avg):>8s} +/- {_val(l_std):>6s}  m")
    print(f"  {'Path Smoothness (PS)':<30s} {_val(ps_avg,'.3f'):>8s} +/- {_val(ps_std,'.3f')}")
    print(f"  {'Safety Event Freq (SF)':<30s} {sf_total:>6.3f}  / 1000 steps")
    print(f"  {'Composite Score (CPS)':<30s} {cps:>6.3f}")
    print()
    print(f"  Safety event breakdown               count    /1000 steps")
    print(f"  {'-'*58}")
    for name, count in safety.items():
        print(f"    {name:<30s}  {count:>5d}     {sf_breakdown[name]:>8.3f}")
    print(f"    {'TOTAL':<30s}  {sf_total_events:>5d}     {sf_total:>8.3f}")
    print(f"\n  Total env steps: {total_steps}")

    # -- save results --
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.dirname(os.path.abspath(__file__))
    result_file = os.path.join(out_dir, f"eval_results_{ts}.txt")
    with open(result_file, "w") as f:
        f.write(f"Navigation Performance Evaluation\n{'='*62}\n")
        f.write(f"timestamp  : {ts}\n")
        f.write(f"checkpoint : {args.checkpoint}\n")
        f.write(f"world      : {args.world}\n")
        f.write(f"goals      : {args.goals}\n")
        f.write(f"max_steps  : {args.max_steps}\n")
        f.write(f"seed       : {args.seed}\n\n")
        f.write(f"Success Rate (SR)       : {sr_pct:.1f} %\n")
        f.write(f"Avg Arrival Time (T)    : {_val(t_avg)} +/- {_val(t_std)} steps\n")
        f.write(f"Avg Path Length (L)     : {_val(l_avg)} +/- {_val(l_std)} m\n")
        f.write(f"Path Smoothness (PS)    : {_val(ps_avg,'.3f')} +/- {_val(ps_std,'.3f')}\n")
        f.write(f"Safety Event Freq (SF)  : {sf_total:.3f} /1000 steps\n")
        f.write(f"Composite Score (CPS)   : {cps:.3f}\n")
        f.write(f"\nSafety breakdown:\n")
        for name, count in safety.items():
            f.write(f"  {name}: {count}  ({sf_breakdown[name]:.3f} /1000)\n")
    print(f"\nResults saved to  {result_file}")

    env.close()


if __name__ == "__main__":
    main()
