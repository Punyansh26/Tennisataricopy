#!/usr/bin/env python3
"""
Reinforcement Learning Training Script for Atari Tennis
Uses PPO (Proximal Policy Optimization) with stable-baselines3
FIXED VERSION - Handles ALE namespace issues
"""

import os
import numpy as np
import gymnasium as gym
from gymnasium import Wrapper

# CRITICAL: Register ALE environments before anything else
try:
    import ale_py
    gym.register_envs(ale_py)
    print("✓ ALE environments registered successfully")
except Exception as e:
    print(f"Warning: Could not register ALE environments: {e}")
    print("Attempting to continue anyway...")

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.monitor import Monitor
import matplotlib.pyplot as plt

# Create directories for saving models and logs
os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)
os.makedirs("tensorboard_logs", exist_ok=True)


class TennisRewardShaping(Wrapper):
    """
    Custom reward wrapper to encourage active play in Tennis.
    Penalizes inactivity (NOOP action) and rewards hitting the ball.
    """
    def __init__(self, env, inactivity_penalty=-0.01, movement_reward=0.005):
        super().__init__(env)
        self.inactivity_penalty = inactivity_penalty
        self.movement_reward = movement_reward
        self.last_action = None
        self.consecutive_noops = 0
        self.prev_score = 0
        
    def reset(self, **kwargs):
        self.last_action = None
        self.consecutive_noops = 0
        self.prev_score = 0
        return self.env.reset(**kwargs)
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Track consecutive NOOP actions (action 0 is typically NOOP in Atari)
        if action == 0:
            self.consecutive_noops += 1
            # Heavy penalty for standing still
            if self.consecutive_noops > 10:
                reward += self.inactivity_penalty * (self.consecutive_noops - 10)
        else:
            self.consecutive_noops = 0
            # Small reward for taking action
            reward += self.movement_reward
        
        # Extra reward for scoring (positive reward means we scored)
        if reward > 0:
            reward += 0.5  # Bonus for scoring
        # Extra penalty for opponent scoring
        elif reward < 0:
            reward -= 0.2  # Additional penalty
        
        self.last_action = action
        
        return obs, reward, terminated, truncated, info


def find_tennis_env():
    """Find which Tennis environment name works."""
    env_names = [
        "ALE/Tennis-v5",
        "Tennis-v5",
        "TennisNoFrameskip-v4",
        "Tennis-v4"
    ]
    
    for name in env_names:
        try:
            env = gym.make(name)
            env.close()
            print(f"✓ Found working environment: {name}")
            return name
        except Exception as e:
            continue
    
    raise RuntimeError(
        "Could not find any Tennis environment!\n"
        "Please install ALE properly:\n"
        "  pip install 'gymnasium[atari,accept-rom-license]'\n"
        "  pip install ale-py\n"
        "Or manually:\n"
        "  pip install autorom\n"
        "  AutoROM --accept-license"
    )


def find_best_available_model(preferred_path=None):
    """
    Find the best available trained model.
    
    Priority order:
    1. User-specified path (if provided and exists)
    2. models/ppo_tennis_final.zip (completed training)
    3. models/best/best_model.zip (best from evaluation)
    4. models/ppo_tennis_interrupted.zip (interrupted training)
    5. Latest checkpoint by steps (highest number)
    
    Args:
        preferred_path: Specific model path to try first (without .zip)
    
    Returns:
        Path to model (without .zip extension), or None if no model found
    """
    import re
    
    print("\n🔍 Searching for trained model...")
    
    # Check if user specified a path and it exists
    if preferred_path and os.path.exists(f"{preferred_path}.zip"):
        print(f"✓ Using specified model: {preferred_path}.zip")
        return preferred_path
    
    # Priority 1: Final model (completed training)
    if os.path.exists("models/ppo_tennis_final.zip"):
        print("✓ Found final model: models/ppo_tennis_final.zip")
        return "models/ppo_tennis_final"
    
    # Priority 2: Best model from evaluation
    if os.path.exists("models/best/best_model.zip"):
        print("✓ Found best model: models/best/best_model.zip")
        return "models/best/best_model"
    
    # Priority 3: Interrupted model
    if os.path.exists("models/ppo_tennis_interrupted.zip"):
        print("✓ Found interrupted model: models/ppo_tennis_interrupted.zip")
        return "models/ppo_tennis_interrupted"
    
    # Priority 4: Latest checkpoint by step count
    if os.path.exists("models"):
        checkpoints = []
        for file in os.listdir("models"):
            if file.startswith("ppo_tennis_") and file.endswith("_steps.zip"):
                # Extract step number: ppo_tennis_50000_steps.zip -> 50000
                match = re.search(r'_(\d+)_steps\.zip$', file)
                if match:
                    steps = int(match.group(1))
                    model_path = os.path.join("models", file[:-4])  # Remove .zip
                    checkpoints.append((steps, model_path))
        
        if checkpoints:
            # Sort by steps (highest first)
            checkpoints.sort(reverse=True)
            latest_steps, latest_path = checkpoints[0]
            print(f"✓ Found latest checkpoint: {latest_path}.zip ({latest_steps:,} steps)")
            return latest_path
    
    # No model found
    print("\n⚠ No trained model found!")
    print("\nSearched for:")
    print("  1. models/ppo_tennis_final.zip")
    print("  2. models/best/best_model.zip")
    print("  3. models/ppo_tennis_interrupted.zip")
    print("  4. models/ppo_tennis_*_steps.zip")
    
    return None


def make_atari_env(env_id=None, render_mode=None):
    """
    Create and wrap an Atari environment with standard preprocessing.
    
    Args:
        env_id: The Atari environment ID (will auto-detect if None)
        render_mode: Rendering mode (None, 'human', or 'rgb_array')
    
    Returns:
        Wrapped Gym environment
    """
    if env_id is None:
        env_id = find_tennis_env()
    
    def _init():
        env = gym.make(env_id, render_mode=render_mode)
        env = AtariWrapper(env)
        env = TennisRewardShaping(env)  # Add custom reward shaping
        env = Monitor(env, filename="logs/")
        return env
    
    return _init


def train_agent(
    total_timesteps=50_000,
    learning_rate=5e-4,
    n_steps=128,
    batch_size=256,
    n_epochs=4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.02,
    save_freq=10_000,
    env_id=None,
):
    """
    Train a PPO agent on Atari Tennis.
    
    Args:
        total_timesteps: Total number of environment steps to train for
        learning_rate: Learning rate for the optimizer
        n_steps: Number of steps to run for each environment per update
        batch_size: Minibatch size
        n_epochs: Number of epoch when optimizing the surrogate loss
        gamma: Discount factor
        gae_lambda: Factor for trade-off of bias vs variance for GAE
        clip_range: Clipping parameter for PPO
        ent_coef: Entropy coefficient for the loss calculation
        save_freq: Save model checkpoint every save_freq steps
        env_id: Environment ID (auto-detected if None)
    """
    # Find working environment
    if env_id is None:
        env_id = find_tennis_env()
    
    print("=" * 60)
    print("Training RL Agent on Atari Tennis")
    print("=" * 60)
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Learning rate: {learning_rate}")
    print(f"Environment: {env_id}")
    print("=" * 60)
    
    # Create the vectorized environment
    env = DummyVecEnv([make_atari_env(env_id)])
    env = VecFrameStack(env, n_stack=4)  # Stack 4 frames for temporal information
    
    # Create evaluation environment
    eval_env = DummyVecEnv([make_atari_env(env_id)])
    eval_env = VecFrameStack(eval_env, n_stack=4)
    
    # Set up callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq,
        save_path="models/",
        name_prefix="ppo_tennis",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="models/best/",
        log_path="logs/",
        eval_freq=10_000,
        deterministic=True,
        render=False,
        n_eval_episodes=5,
    )
    
    # Initialize the PPO agent
    model = PPO(
        "CnnPolicy",  # CNN policy for processing image observations
        env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        verbose=1,
        tensorboard_log="tensorboard_logs/",
        device="auto",  # Automatically use GPU if available
    )
    
    print("\nModel architecture:")
    print(model.policy)
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    
    # Train the agent
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[checkpoint_callback, eval_callback],
            progress_bar=False,  # Set to False to avoid needing tqdm/rich
        )
        
        # Save the final model
        model.save("models/ppo_tennis_final")
        print("\nTraining completed successfully!")
        print(f"Final model saved to: models/ppo_tennis_final.zip")
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user!")
        model.save("models/ppo_tennis_interrupted")
        print(f"Model saved to: models/ppo_tennis_interrupted.zip")
    
    finally:
        env.close()
        eval_env.close()
    
    return model


def test_agent(model_path="models/ppo_tennis_final", n_episodes=5, render=True, env_id=None):
    """
    Test a trained agent.
    
    Args:
        model_path: Path to the saved model (without .zip extension)
        n_episodes: Number of episodes to run
        render: Whether to render the environment
        env_id: Environment ID (auto-detected if None)
    """
    print("\n" + "=" * 60)
    print("Testing Trained Agent")
    print("=" * 60)
    
    # Smart model selection: find best available model
    actual_model_path = find_best_available_model(model_path)
    if actual_model_path is None:
        print("\n✗ No trained model found!")
        print("\nPlease train a model first:")
        print("  python traintennis.py --mode train")
        return None, None
    
    # Find working environment
    if env_id is None:
        env_id = find_tennis_env()
    
    # Load the trained model
    print(f"\nLoading model: {actual_model_path}.zip")
    model = PPO.load(actual_model_path)
    
    # Create environment for testing
    render_mode = "human" if render else None
    env = gym.make(env_id, render_mode=render_mode)
    env = AtariWrapper(env)
    
    # Stack frames manually for testing
    from collections import deque
    frame_stack = deque(maxlen=4)
    
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        
        # Initialize frame stack
        for _ in range(4):
            frame_stack.append(obs)
        
        # Create stacked observation with correct shape
        stacked_obs = np.array(frame_stack)
        # Remove extra dimension if present: (4, 84, 84, 1) -> (4, 84, 84)
        if stacked_obs.ndim == 4 and stacked_obs.shape[-1] == 1:
            stacked_obs = stacked_obs.squeeze(-1)
        
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            # Predict action
            action, _states = model.predict(stacked_obs, deterministic=True)
            
            # Take action
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Update frame stack
            frame_stack.append(obs)
            
            # Create stacked observation with correct shape
            stacked_obs = np.array(frame_stack)
            # Remove extra dimension if present
            if stacked_obs.ndim == 4 and stacked_obs.shape[-1] == 1:
                stacked_obs = stacked_obs.squeeze(-1)
            
            episode_reward += reward
            episode_length += 1
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, Length = {episode_length}")
    
    env.close()
    
    print("\n" + "=" * 60)
    print("Test Results:")
    print(f"Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average Length: {np.mean(episode_lengths):.2f} ± {np.std(episode_lengths):.2f}")
    print("=" * 60)
    
    return episode_rewards, episode_lengths


def plot_training_progress(log_dir="logs/"):
    """
    Plot training progress from logs.
    """
    try:
        from stable_baselines3.common.results_plotter import load_results, ts2xy
        
        results = load_results(log_dir)
        x, y = ts2xy(results, "timesteps")
        
        plt.figure(figsize=(12, 5))
        
        # Plot rewards
        plt.subplot(1, 2, 1)
        plt.plot(x, y)
        plt.xlabel("Timesteps")
        plt.ylabel("Episode Reward")
        plt.title("Training Progress: Episode Rewards")
        plt.grid(True)
        
        # Plot moving average
        plt.subplot(1, 2, 2)
        window = 50
        if len(y) >= window:
            moving_avg = np.convolve(y, np.ones(window)/window, mode='valid')
            plt.plot(moving_avg)
            plt.xlabel("Episodes")
            plt.ylabel("Moving Average Reward")
            plt.title(f"Training Progress: {window}-Episode Moving Average")
            plt.grid(True)
        
        plt.tight_layout()
        plt.savefig("training_progress.png", dpi=150)
        print(f"\nTraining progress plot saved to: training_progress.png")
        
    except Exception as e:
        print(f"Could not plot training progress: {e}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train or test RL agent on Atari Tennis")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test", "both"],
                       help="Mode: train, test, or both")
    parser.add_argument("--timesteps", type=int, default=50_000,
                       help="Total timesteps for training")
    parser.add_argument("--lr", type=float, default=2.5e-4,
                       help="Learning rate")
    parser.add_argument("--model", type=str, default="models/ppo_tennis_final",
                       help="Path to model for testing (without .zip)")
    parser.add_argument("--test-episodes", type=int, default=5,
                       help="Number of episodes for testing")
    parser.add_argument("--no-render", action="store_true",
                       help="Disable rendering during testing")
    
    args = parser.parse_args()
    
    # First, verify environment is available
    print("Checking for Atari Tennis environment...")
    try:
        env_id = find_tennis_env()
    except RuntimeError as e:
        print(f"\n✗ ERROR: {e}")
        exit(1)
    
    if args.mode in ["train", "both"]:
        print("\nStarting training phase...\n")
        model = train_agent(
            total_timesteps=args.timesteps,
            learning_rate=args.lr,
            env_id=env_id,
        )
        plot_training_progress()
        
        if args.mode == "train":
            print("\nTo test the trained agent, run:")
            print("python train_tennis_rl_fixed.py --mode test")
    
    if args.mode in ["test", "both"]:
        print("\nStarting testing phase...\n")
        test_agent(
            model_path=args.model,
            n_episodes=args.test_episodes,
            render=not args.no_render,
            env_id=env_id,
        )