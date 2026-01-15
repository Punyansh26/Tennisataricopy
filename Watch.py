#!/usr/bin/env python3
"""
Watch your trained agent play Atari Tennis with live rendering
"""

import numpy as np
import gymnasium as gym
import ale_py
from collections import deque
import time
import os
# Register ALE environments
gym.register_envs(ale_py)


def find_tennis_env():
    """Find which Tennis environment name works."""
    env_names = ["ALE/Tennis-v5", "Tennis-v5", "TennisNoFrameskip-v4"]
    for name in env_names:
        try:
            env = gym.make(name)
            env.close()
            return name
        except:
            continue
    raise RuntimeError("Could not find Tennis environment!")


def find_best_available_model(preferred_path=None):
    """
    Find the best available trained model.
    
    Priority order:
    1. User-specified path (if provided and exists)
    2. models/ppo_tennis_final.zip
    3. models/best/best_model.zip
    4. models/ppo_tennis_interrupted.zip
    5. Latest checkpoint
    """
    import re
    
    print("\n🔍 Searching for trained model...")
    
    # Check user-specified path
    if preferred_path and os.path.exists(f"{preferred_path}.zip"):
        print(f"✓ Using: {preferred_path}.zip")
        return preferred_path
    
    # Check final model
    if os.path.exists("models/ppo_tennis_final.zip"):
        print("✓ Found: models/ppo_tennis_final.zip (completed training)")
        return "models/ppo_tennis_final"
    
    # Check best model
    if os.path.exists("models/best/best_model.zip"):
        print("✓ Found: models/best/best_model.zip (best from evaluation)")
        return "models/best/best_model"
    
    # Check interrupted model
    if os.path.exists("models/ppo_tennis_interrupted.zip"):
        print("✓ Found: models/ppo_tennis_interrupted.zip (interrupted training)")
        return "models/ppo_tennis_interrupted"
    
    # Check for checkpoints
    if os.path.exists("models"):
        checkpoints = []
        for file in os.listdir("models"):
            if file.startswith("ppo_tennis_") and file.endswith("_steps.zip"):
                match = re.search(r'_(\d+)_steps\.zip$', file)
                if match:
                    steps = int(match.group(1))
                    checkpoints.append((steps, os.path.join("models", file[:-4])))
        
        if checkpoints:
            checkpoints.sort(reverse=True)
            steps, path = checkpoints[0]
            print(f"✓ Found: {path}.zip (latest checkpoint: {steps:,} steps)")
            return path
    
    return None


def watch_agent(
    model_path="models/ppo_tennis_final",
    n_episodes=5,
    render_mode="human",
    sleep_time=0.02,
    deterministic=True
):
    """
    Watch a trained agent play Tennis with live rendering.
    
    Args:
        model_path: Path to saved model (without .zip)
        n_episodes: Number of episodes to watch
        render_mode: 'human' for window, 'rgb_array' for programmatic
        sleep_time: Delay between frames (seconds) - slow down to watch better
        deterministic: If True, agent always picks best action (no randomness)
    """
    print("=" * 60)
    print("WATCHING TRAINED AGENT PLAY TENNIS")
    print("=" * 60)
    
    # Find best available model
    actual_model_path = find_best_available_model(model_path)
    if actual_model_path is None:
        print("\n✗ No trained model found!")
        print("\nPlease train a model first:")
        print("  python traintennis.py --mode train")
        return None, None
    
    # Load the trained model
    from stable_baselines3 import PPO
    print(f"\nLoading model...")
    model = PPO.load(actual_model_path)
    print("✓ Model loaded successfully!")
    
    # Find and create environment
    env_id = find_tennis_env()
    print(f"✓ Using environment: {env_id}")
    
    # Create environment with rendering
    env = gym.make(env_id, render_mode=render_mode)
    
    # Apply same preprocessing as training
    from stable_baselines3.common.atari_wrappers import AtariWrapper
    env = AtariWrapper(env)
    
    print(f"\n{'='*60}")
    print(f"Starting {n_episodes} episode(s)")
    print(f"Press Ctrl+C to stop early")
    print(f"{'='*60}\n")
    
    episode_rewards = []
    episode_lengths = []
    
    try:
        for episode in range(n_episodes):
            obs, info = env.reset()
            
            # Stack frames for temporal info
            frame_stack = deque(maxlen=4)
            for _ in range(4):
                frame_stack.append(obs)
            
            # Create stacked observation with correct shape (4, 84, 84)
            stacked_obs = np.array(frame_stack)
            # Remove extra dimension if present: (4, 84, 84, 1) -> (4, 84, 84)
            if stacked_obs.ndim == 4 and stacked_obs.shape[-1] == 1:
                stacked_obs = stacked_obs.squeeze(-1)
            
            episode_reward = 0
            episode_length = 0
            done = False
            
            print(f"\n🎾 Episode {episode + 1}/{n_episodes}")
            print("-" * 40)
            
            while not done:
                # Agent predicts action
                action, _states = model.predict(stacked_obs, deterministic=deterministic)
                
                # Take action in environment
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
                
                # Add delay so you can see what's happening
                if sleep_time > 0:
                    time.sleep(sleep_time)
                
                # Show live stats every 100 steps
                if episode_length % 100 == 0:
                    print(f"  Step {episode_length}: Reward so far = {episode_reward:.1f}")
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            print(f"\n✓ Episode {episode + 1} Complete:")
            print(f"  Final Reward: {episode_reward:.2f}")
            print(f"  Episode Length: {episode_length} steps")
            
    except KeyboardInterrupt:
        print("\n\n⏸ Stopped by user")
    
    finally:
        env.close()
    
    # Print summary
    if episode_rewards:
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print(f"Episodes played: {len(episode_rewards)}")
        print(f"Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
        print(f"Best Reward: {np.max(episode_rewards):.2f}")
        print(f"Worst Reward: {np.min(episode_rewards):.2f}")
        print(f"Average Length: {np.mean(episode_lengths):.1f} steps")
        print("=" * 60)
    
    return episode_rewards, episode_lengths


def watch_comparison(model_path="models/ppo_tennis_final", n_episodes=3):
    """
    Watch both deterministic and stochastic (random) agent behavior.
    """
    print("\n" + "=" * 60)
    print("DETERMINISTIC vs STOCHASTIC COMPARISON")
    print("=" * 60)
    
    print("\n[1/2] Watching DETERMINISTIC agent (always picks best action)...")
    input("Press Enter to start...")
    det_rewards, _ = watch_agent(model_path, n_episodes, deterministic=True)
    
    print("\n[2/2] Watching STOCHASTIC agent (samples from policy)...")
    input("Press Enter to start...")
    stoch_rewards, _ = watch_agent(model_path, n_episodes, deterministic=False)
    
    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)
    print(f"Deterministic avg: {np.mean(det_rewards):.2f}")
    print(f"Stochastic avg:    {np.mean(stoch_rewards):.2f}")
    print("=" * 60)


def watch_checkpoints(n_episodes=2):
    """
    Compare multiple checkpoints to see learning progress.
    """
    import os
    
    print("\n" + "=" * 60)
    print("WATCHING LEARNING PROGRESS")
    print("=" * 60)
    
    # Find all checkpoint files
    checkpoints = []
    if os.path.exists("models"):
        for file in sorted(os.listdir("models")):
            if file.startswith("ppo_tennis_") and file.endswith("_steps.zip"):
                model_path = os.path.join("models", file[:-4])  # Remove .zip
                checkpoints.append(model_path)
    
    if not checkpoints:
        print("No checkpoint files found in models/")
        return
    
    print(f"\nFound {len(checkpoints)} checkpoints:")
    for i, cp in enumerate(checkpoints):
        print(f"  {i+1}. {os.path.basename(cp)}")
    
    # Watch each checkpoint
    all_results = {}
    for checkpoint in checkpoints:
        print(f"\n{'='*60}")
        print(f"Watching: {os.path.basename(checkpoint)}")
        print(f"{'='*60}")
        
        try:
            rewards, _ = watch_agent(checkpoint, n_episodes, sleep_time=0.01)
            all_results[checkpoint] = np.mean(rewards)
        except Exception as e:
            print(f"Error loading {checkpoint}: {e}")
            continue
    
    # Show progress
    print("\n" + "=" * 60)
    print("LEARNING PROGRESS")
    print("=" * 60)
    for checkpoint, avg_reward in all_results.items():
        print(f"{os.path.basename(checkpoint):30s}: {avg_reward:6.2f}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Watch trained Tennis agent play")
    parser.add_argument("--model", type=str, default="models/ppo_tennis_final",
                       help="Path to model (without .zip)")
    parser.add_argument("--episodes", type=int, default=5,
                       help="Number of episodes to watch")
    parser.add_argument("--speed", type=float, default=0.02,
                       help="Delay between frames (0 = fast, 0.05 = slow)")
    parser.add_argument("--random", action="store_true",
                       help="Use stochastic policy (adds randomness)")
    parser.add_argument("--compare", action="store_true",
                       help="Compare deterministic vs stochastic")
    parser.add_argument("--checkpoints", action="store_true",
                       help="Watch all saved checkpoints")
    
    args = parser.parse_args()
    
    try:
        if args.checkpoints:
            watch_checkpoints(n_episodes=args.episodes)
        elif args.compare:
            watch_comparison(args.model, n_episodes=args.episodes)
        else:
            watch_agent(
                model_path=args.model,
                n_episodes=args.episodes,
                sleep_time=args.speed,
                deterministic=not args.random
            )
    except FileNotFoundError:
        print(f"\n✗ Model not found: {args.model}.zip")
        print("\nAvailable models:")
        import os
        if os.path.exists("models"):
            for file in os.listdir("models"):
                if file.endswith(".zip"):
                    print(f"  - {file[:-4]}")
        else:
            print("  (No models directory found)")
        print("\nTrain a model first with:")
        print("  python traintennis.py --mode train")
    except KeyboardInterrupt:
        print("\n\nStopped by user")