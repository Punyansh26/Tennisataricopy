#!/usr/bin/env python3
"""
Quick demo script to verify Atari Tennis environment setup
Handles both gym and gymnasium installations
"""

import numpy as np
import sys


def check_imports():
    """Check which packages are available."""
    print("Checking installed packages...")
    
    packages = {
        'gymnasium': False,
        'gym': False,
        'ale_py': False,
        'stable_baselines3': False
    }
    
    try:
        import gymnasium
        packages['gymnasium'] = True
        print("  ✓ gymnasium installed")
    except ImportError:
        print("  ✗ gymnasium NOT installed")
    
    try:
        import gym
        packages['gym'] = True
        print("  ✓ gym installed (deprecated)")
    except ImportError:
        print("  ✗ gym NOT installed")
    
    try:
        import ale_py
        packages['ale_py'] = True
        print("  ✓ ale_py installed")
    except ImportError:
        print("  ✗ ale_py NOT installed")
    
    try:
        import stable_baselines3
        packages['stable_baselines3'] = True
        print("  ✓ stable_baselines3 installed")
    except ImportError:
        print("  ✗ stable_baselines3 NOT installed")
    
    return packages


def print_installation_instructions():
    """Print detailed installation instructions."""
    print("\n" + "=" * 60)
    print("INSTALLATION INSTRUCTIONS")
    print("=" * 60)
    print("\nStep 1: Uninstall old gym (if present)")
    print("  pip uninstall gym -y")
    
    print("\nStep 2: Install gymnasium with Atari support")
    print("  pip install 'gymnasium[atari,accept-rom-license]'")
    
    print("\nStep 3: Install stable-baselines3 and dependencies")
    print("  pip install stable-baselines3 torch")
    
    print("\nAlternative: Install all components separately")
    print("  pip install gymnasium")
    print("  pip install ale-py")
    print("  pip install autorom")
    print("  AutoROM --accept-license")
    print("  pip install stable-baselines3")
    
    print("\nStep 4: Verify installation")
    print("  python demo_environment_fixed.py")
    print("=" * 60)


def test_environment():
    """Test that the environment loads and runs correctly."""
    print("\n" + "=" * 60)
    print("Testing Atari Tennis Environment")
    print("=" * 60)
    
    # Try importing gymnasium first
    try:
        import gymnasium as gym
        from gymnasium.wrappers import AtariPreprocessing
        print("Using: gymnasium (recommended)")
    except ImportError:
        try:
            import gym
            from gym.wrappers import AtariPreprocessing
            print("Using: gym (deprecated - please upgrade to gymnasium)")
        except ImportError:
            print("\n✗ Neither gymnasium nor gym is installed!")
            print_installation_instructions()
            return False
    
    # Try creating environment
    try:
        # Try different environment names
        env_names = [
            "ALE/Tennis-v5",
            "Tennis-v5", 
            "Tennis-v4",
            "TennisNoFrameskip-v4"
        ]
        
        env = None
        env_name = None
        
        for name in env_names:
            try:
                print(f"\nTrying to create environment: {name}")
                env = gym.make(name, render_mode="rgb_array")
                env_name = name
                print(f"✓ Environment '{name}' created successfully")
                break
            except Exception as e:
                print(f"  ✗ Failed: {e}")
                continue
        
        if env is None:
            print("\n✗ Could not create any Tennis environment!")
            print("\nCommon issues:")
            print("  1. ALE ROMs not installed")
            print("  2. ale-py package missing")
            print("  3. Wrong environment name")
            print_installation_instructions()
            return False
        
        # Reset environment
        obs, info = env.reset()
        print(f"✓ Environment reset successfully")
        print(f"  - Observation shape: {obs.shape}")
        print(f"  - Observation dtype: {obs.dtype}")
        
        # Check action space
        print(f"✓ Action space: {env.action_space}")
        print(f"  - Number of actions: {env.action_space.n}")
        
        # Show action meanings
        try:
            actions = env.unwrapped.get_action_meanings()
            print(f"✓ Actions available: {len(actions)}")
            print("\nFirst 5 actions:")
            for i, action in enumerate(actions[:5]):
                print(f"  {i}: {action}")
        except:
            print("  (Action meanings not available)")
        
        # Try a few steps
        print("\nTesting environment dynamics...")
        for i in range(5):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"  Step {i+1}: action={action}, reward={reward:.1f}")
            
            if terminated or truncated:
                obs, info = env.reset()
                print("  (Episode ended, reset)")
        
        env.close()
        
        print("\n" + "=" * 60)
        print("✓ ALL TESTS PASSED!")
        print("=" * 60)
        print(f"\nYour environment is: {env_name}")
        print("You can now run the training script!")
        return True
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("\nFull error details:")
        import traceback
        traceback.print_exc()
        print_installation_instructions()
        return False


def run_random_agent(n_episodes=3, max_steps=500):
    """Run a random agent to show baseline performance."""
    try:
        import gymnasium as gym
    except ImportError:
        import gym
    
    print("\n" + "=" * 60)
    print("Running Random Agent (Baseline)")
    print("=" * 60)
    
    # Try to create environment
    env = None
    for name in ["ALE/Tennis-v5", "Tennis-v5", "TennisNoFrameskip-v4"]:
        try:
            env = gym.make(name, render_mode="rgb_array")
            print(f"Using environment: {name}\n")
            break
        except:
            continue
    
    if env is None:
        print("✗ Could not create environment for testing")
        return
    
    episode_rewards = []
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        
        for step in range(max_steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            
            if terminated or truncated:
                break
        
        episode_rewards.append(episode_reward)
        print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, Steps = {step + 1}")
    
    env.close()
    
    print("\n" + "=" * 60)
    print("Random Agent Results:")
    print(f"Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print("=" * 60)
    print("\nNote: Random agents typically score around -21.0")
    print("A trained agent should achieve much higher scores!")


if __name__ == "__main__":
    print("=" * 60)
    print("ATARI TENNIS RL - ENVIRONMENT DIAGNOSTIC")
    print("=" * 60)
    
    # Check what's installed
    packages = check_imports()
    
    print("\n" + "=" * 60)
    print("DIAGNOSIS")
    print("=" * 60)
    
    if not packages['gymnasium'] and not packages['gym']:
        print("✗ CRITICAL: No gym environment package installed")
        print_installation_instructions()
        sys.exit(1)
    
    if not packages['ale_py']:
        print("✗ WARNING: ale_py not installed (needed for Atari)")
        print("  Install with: pip install ale-py")
    
    if not packages['stable_baselines3']:
        print("⚠ WARNING: stable_baselines3 not installed (needed for training)")
        print("  Install with: pip install stable-baselines3")
    
    # Test environment
    success = test_environment()
    
    if success:
        # Run random agent demo
        try:
            response = input("\nRun random agent demo? (y/n): ").lower()
            if response == 'y':
                run_random_agent(n_episodes=3)
        except:
            pass
        
        print("\n" + "=" * 60)
        print("NEXT STEPS")
        print("=" * 60)
        print("1. Train an agent:")
        print("   python train_tennis_rl.py --mode train")
        print("\n2. Test trained agent:")
        print("   python train_tennis_rl.py --mode test")
        print("=" * 60)
    else:
        print("\n✗ Environment test failed")
        print("Please follow the installation instructions above.")
        sys.exit(1)