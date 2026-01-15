#!/usr/bin/env python3
"""
Record video of your trained agent playing Tennis
"""

import numpy as np
import gymnasium as gym
import ale_py
from collections import deque
from gymnasium.wrappers import RecordVideo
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
    """Find the best available trained model."""
    import re
    
    if preferred_path and os.path.exists(f"{preferred_path}.zip"):
        return preferred_path
    
    if os.path.exists("models/ppo_tennis_final.zip"):
        return "models/ppo_tennis_final"
    
    if os.path.exists("models/best/best_model.zip"):
        return "models/best/best_model"
    
    if os.path.exists("models/ppo_tennis_interrupted.zip"):
        return "models/ppo_tennis_interrupted"
    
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
            return checkpoints[0][1]
    
    return None


def record_agent_video(
    model_path="models/ppo_tennis_final",
    n_episodes=3,
    video_folder="videos",
    video_name="tennis_agent",
    fps=30
):
    """
    Record video of trained agent playing.
    
    Args:
        model_path: Path to saved model (without .zip)
        n_episodes: Number of episodes to record
        video_folder: Where to save videos
        video_name: Prefix for video filename
        fps: Frames per second for video
    """
    print("=" * 60)
    print("RECORDING AGENT VIDEO")
    print("=" * 60)
    
    # Find best available model
    actual_model_path = find_best_available_model(model_path)
    if actual_model_path is None:
        print("\n✗ No trained model found!")
        print("\nPlease train a model first:")
        print("  python traintennis.py --mode train")
        return None
    
    # Create video directory
    os.makedirs(video_folder, exist_ok=True)
    
    # Load model
    from stable_baselines3 import PPO
    print(f"\nLoading model: {actual_model_path}.zip")
    model = PPO.load(actual_model_path)
    print("✓ Model loaded")
    
    # Find environment
    env_id = find_tennis_env()
    print(f"✓ Environment: {env_id}")
    
    # Create environment with video recording
    env = gym.make(env_id, render_mode="rgb_array")
    
    # Wrap with video recorder
    env = RecordVideo(
        env,
        video_folder=video_folder,
        name_prefix=video_name,
        episode_trigger=lambda x: True,  # Record all episodes
        disable_logger=True
    )
    
    # Apply preprocessing
    from stable_baselines3.common.atari_wrappers import AtariWrapper
    env = AtariWrapper(env)
    
    print(f"\n🎬 Recording {n_episodes} episode(s)...")
    print(f"Videos will be saved to: {video_folder}/")
    
    episode_rewards = []
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        
        # Frame stacking
        frame_stack = deque(maxlen=4)
        for _ in range(4):
            frame_stack.append(obs)
        
        # Create stacked observation with correct shape
        stacked_obs = np.array(frame_stack)
        # Remove extra dimension if present: (4, 84, 84, 1) -> (4, 84, 84)
        if stacked_obs.ndim == 4 and stacked_obs.shape[-1] == 1:
            stacked_obs = stacked_obs.squeeze(-1)
        
        episode_reward = 0
        done = False
        
        print(f"\nRecording episode {episode + 1}/{n_episodes}...", end="", flush=True)
        
        while not done:
            action, _ = model.predict(stacked_obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            frame_stack.append(obs)
            
            # Create stacked observation with correct shape
            stacked_obs = np.array(frame_stack)
            # Remove extra dimension if present
            if stacked_obs.ndim == 4 and stacked_obs.shape[-1] == 1:
                stacked_obs = stacked_obs.squeeze(-1)
            episode_reward += reward
        
        episode_rewards.append(episode_reward)
        print(f" Reward: {episode_reward:.2f}")
    
    env.close()
    
    print("\n" + "=" * 60)
    print("✓ RECORDING COMPLETE")
    print("=" * 60)
    print(f"Average Reward: {np.mean(episode_rewards):.2f}")
    print(f"\nVideos saved to: {video_folder}/")
    
    # List created videos
    print("\nCreated files:")
    if os.path.exists(video_folder):
        for file in sorted(os.listdir(video_folder)):
            if file.endswith(".mp4"):
                filepath = os.path.join(video_folder, file)
                size_mb = os.path.getsize(filepath) / (1024 * 1024)
                print(f"  - {file} ({size_mb:.1f} MB)")
    
    return episode_rewards


def create_comparison_video():
    """Record videos of multiple checkpoints for comparison."""
    import os
    
    print("=" * 60)
    print("CREATING LEARNING PROGRESSION VIDEO")
    print("=" * 60)
    
    # Find checkpoints
    checkpoints = []
    if os.path.exists("models"):
        for file in sorted(os.listdir("models")):
            if file.startswith("ppo_tennis_") and file.endswith("_steps.zip"):
                checkpoints.append(os.path.join("models", file[:-4]))
    
    if len(checkpoints) < 2:
        print("Need at least 2 checkpoints for comparison")
        return
    
    print(f"\nFound {len(checkpoints)} checkpoints")
    print("Recording video for each...\n")
    
    # Record each checkpoint
    for i, checkpoint in enumerate(checkpoints):
        name = os.path.basename(checkpoint)
        print(f"[{i+1}/{len(checkpoints)}] Recording {name}...")
        
        try:
            record_agent_video(
                model_path=checkpoint,
                n_episodes=2,
                video_folder="videos/comparison",
                video_name=f"checkpoint_{i+1}_{name}"
            )
        except Exception as e:
            print(f"Error: {e}")
    
    print("\n" + "=" * 60)
    print("✓ ALL VIDEOS RECORDED")
    print("=" * 60)
    print("Videos saved to: videos/comparison/")
    print("\nYou can now:")
    print("1. Watch videos side-by-side to see improvement")
    print("2. Create a compilation video")
    print("3. Share on social media!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Record video of Tennis agent")
    parser.add_argument("--model", type=str, default="models/ppo_tennis_final",
                       help="Path to model (without .zip)")
    parser.add_argument("--episodes", type=int, default=3,
                       help="Number of episodes to record")
    parser.add_argument("--output", type=str, default="videos",
                       help="Output folder for videos")
    parser.add_argument("--name", type=str, default="tennis_agent",
                       help="Video filename prefix")
    parser.add_argument("--comparison", action="store_true",
                       help="Record all checkpoints for comparison")
    
    args = parser.parse_args()
    
    try:
        if args.comparison:
            create_comparison_video()
        else:
            record_agent_video(
                model_path=args.model,
                n_episodes=args.episodes,
                video_folder=args.output,
                video_name=args.name
            )
    except FileNotFoundError:
        print(f"\n✗ Model not found: {args.model}.zip")
        print("\nTrain a model first!")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()