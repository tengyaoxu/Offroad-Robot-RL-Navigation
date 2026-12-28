# Research snapshot for off-road navigation, based on jackvice/RoboTerrain.
# Local project version; see UPSTREAM.md for attribution and changes.
# Publication copy: clarify active environment in comment.
import sys
import argparse
from datetime import datetime
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.utils import get_linear_fn
# Active snapshot: PPO without curriculum. The curriculum variant is rover_env_test4.
from environments.rover_env_test3 import RoverEnv
#from environments.rover_env_vision import RoverEnvVis
from environments.discrete_rover_env_fused import RoverEnvFused
from stable_baselines3.common.callbacks import CheckpointCallback
#from custom_features_extractor import CustomCombinedExtractor
from stable_baselines3.common.monitor import Monitor


def parse_args():
    parser = argparse.ArgumentParser(description='Train or run PPO agent for rover navigation')
    parser.add_argument('--load', type=str, choices=['True', 'False'], required=True,
                      help='Whether to load from checkpoint (required for predict)')
    parser.add_argument('--mode', type=str, choices=['train', 'predict'], default='train',
                      help='Mode: train or predict')
    parser.add_argument('--world', type=str, choices=['inspect', 'maze', 'island', 'rubicon'], default='inspect',
                      help='Which world to use (inspect, maze, island, rubicon)')
    parser.add_argument('--vision', type=str, choices=['True', 'False'], default='False',
                      help='Whether to use image input')
    parser.add_argument('--checkpoint_name', type=str, help='Path to checkpoint file to load')
    return parser.parse_args()


def make_env(do_vision, world_name):
    def _init():
        if do_vision:
            print('Using Vision + lidar model')
            env = RoverEnvFused(world_n=world_name)
        else:
            print('Using standard lidar model')
            env = RoverEnv(world_n=world_name)
        env = Monitor(env)
        return env
    return _init


def main():
    args = parse_args()
    #do_vision = False
    do_vision = args.vision == 'True' # make True if 'True' else False
    world_name = args.world
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    checkpoint_dir = "./checkpoints"
    tensorboard_dir = f"./tboard_logs/PPO_{world_name}_{timestamp}"
    os.makedirs(checkpoint_dir, exist_ok=True)
 
    learning_rate = 3e-4 #if args.vision else get_linear_fn(3e-4, 2e-4, 1.0)

    # Set up environment
    env = DummyVecEnv([make_env(do_vision, world_name)])  # Note: Pass a list with make_env function

    if args.load == 'True':
        if not args.checkpoint_name:
            raise ValueError("Checkpoint name must be provided when load is True")
        # Load VecNormalize stats so the policy sees properly normalized observations
        import re
        vn_path = re.sub(r'_(\d+)_steps\.zip$', r'_vecnormalize_\1_steps.pkl', args.checkpoint_name)
        if os.path.exists(vn_path):
            from stable_baselines3.common.vec_env import VecNormalize as VNLoad
            env = VNLoad.load(vn_path, env)
            env.training = True
            env.norm_reward = True
            print(f"Loaded VecNormalize stats from {vn_path}")
        else:
            # Fallback: create fresh VecNormalize (no pkl found)
            env = VecNormalize(env, norm_obs=True, norm_reward=True,
                               clip_obs=20., clip_reward=100.,
                               gamma=0.99, epsilon=1e-8)
        # Load existing model
        model = PPO.load(args.checkpoint_name,
                        env=env,
                        tensorboard_log=tensorboard_dir)
                        #policy_kwargs=policy_kwargs)
    else:
        # Create fresh VecNormalize for a new training run
        env = VecNormalize(env, norm_obs=True, norm_reward=True,
                           clip_obs=20., clip_reward=100.,
                           gamma=0.99, epsilon=1e-8)
        # Create new model
        model = PPO("MultiInputPolicy",
                    env,
                    learning_rate = learning_rate,
                    tensorboard_log=tensorboard_dir,
                    verbose=1,
                    clip_range=0.15,
                    n_steps=8192,         # increase long episodes
                    batch_size=256,
                    ent_coef= 0.04
                    )

    if args.mode == 'predict':
        obs = env.reset()
        done = False
        for _ in range(1_000_000):
            action, _states = model.predict(obs, deterministic=True)
            obs, rewards, done, info = env.step(action)
            if done:
                obs = env.reset()
        env.close()
    else:

        # Set up checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=100_000,
            save_path=checkpoint_dir,
            name_prefix=f"ppo_{world_name}_{timestamp}",
            save_replay_buffer=False,
            save_vecnormalize=True
        )
    
        # Train model
        model.learn(
            total_timesteps=5_000_000,
            callback=checkpoint_callback,
            reset_num_timesteps=False if args.load == 'True' else True
        )

        # Save final model
        model.save(f"{checkpoint_dir}/ppo_{world_name}_{timestamp}_final")
        print(f"Final model saved to {checkpoint_dir}/ppo_{world_name}_{timestamp}_final.zip")





if __name__ == "__main__":
    main()
