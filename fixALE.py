#!/usr/bin/env python3
"""
Fix ALE/Atari installation issues
Run this before training if you get "Namespace ALE not found" errors
"""

import sys
import subprocess


def run_command(cmd):
    """Run a command and show output."""
    print(f"\n→ Running: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr)
    return result.returncode == 0


def check_and_fix_ale():
    """Check ALE installation and fix if needed."""
    print("=" * 60)
    print("ALE/ATARI INSTALLATION FIXER")
    print("=" * 60)
    
    # Step 1: Check current installation
    print("\n[Step 1] Checking current installation...")
    
    try:
        import gymnasium as gym
        print("✓ gymnasium is installed")
    except ImportError:
        print("✗ gymnasium NOT installed")
        print("\nInstalling gymnasium...")
        if not run_command(f"{sys.executable} -m pip install gymnasium"):
            print("Failed to install gymnasium")
            return False
    
    try:
        import ale_py
        print("✓ ale_py is installed")
    except ImportError:
        print("✗ ale_py NOT installed")
        print("\nInstalling ale_py...")
        if not run_command(f"{sys.executable} -m pip install ale-py"):
            print("Failed to install ale_py")
            return False
    
    # Step 2: Try to register ALE
    print("\n[Step 2] Registering ALE environments...")
    try:
        import gymnasium as gym
        import ale_py
        gym.register_envs(ale_py)
        print("✓ ALE environments registered")
    except Exception as e:
        print(f"✗ Failed to register ALE: {e}")
        print("\nTrying alternative installation method...")
        
        # Alternative: Install with ROM license acceptance
        print("\n[Step 3] Installing Atari ROMs...")
        commands = [
            f"{sys.executable} -m pip uninstall gym -y",
            f"{sys.executable} -m pip install 'gymnasium[atari,accept-rom-license]'",
            f"{sys.executable} -m pip install ale-py autorom",
        ]
        
        for cmd in commands:
            if not run_command(cmd):
                print(f"Warning: Command failed: {cmd}")
        
        # Try AutoROM
        print("\nAttempting to install ROMs with AutoROM...")
        run_command("AutoROM --accept-license")
    
    # Step 3: Verify it works
    print("\n[Final Check] Testing environment creation...")
    try:
        import gymnasium as gym
        import ale_py
        gym.register_envs(ale_py)
        
        # Try different environment names
        env_names = [
            "ALE/Tennis-v5",
            "Tennis-v5",
            "TennisNoFrameskip-v4"
        ]
        
        success = False
        for name in env_names:
            try:
                env = gym.make(name)
                env.close()
                print(f"✓ SUCCESS! Environment '{name}' works!")
                success = True
                break
            except Exception as e:
                print(f"✗ '{name}' failed: {e}")
        
        if not success:
            print("\n" + "=" * 60)
            print("MANUAL INSTALLATION REQUIRED")
            print("=" * 60)
            print("\nPlease run these commands manually:")
            print("\n1. Uninstall old packages:")
            print("   pip uninstall gym ale-py -y")
            print("\n2. Install fresh:")
            print("   pip install 'gymnasium[atari,accept-rom-license]'")
            print("   pip install ale-py")
            print("\n3. Install ROMs:")
            print("   pip install autorom")
            print("   AutoROM --accept-license")
            print("\n4. Test again:")
            print("   python fix_ale_installation.py")
            print("=" * 60)
            return False
        
        return True
        
    except Exception as e:
        print(f"\n✗ Final check failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def show_next_steps():
    """Show what to do after successful installation."""
    print("\n" + "=" * 60)
    print("INSTALLATION SUCCESSFUL!")
    print("=" * 60)
    print("\nYou can now:")
    print("1. Test the environment:")
    print("   python demo_environment_fixed.py")
    print("\n2. Start training:")
    print("   python train_tennis_rl_fixed.py --mode train")
    print("\n3. Train with fewer steps for testing (faster):")
    print("   python train_tennis_rl_fixed.py --mode train --timesteps 100000")
    print("=" * 60)


if __name__ == "__main__":
    print("\nThis script will attempt to fix ALE/Atari installation issues.")
    print("Press Enter to continue, or Ctrl+C to cancel...")
    try:
        input()
    except KeyboardInterrupt:
        print("\nCancelled.")
        sys.exit(0)
    
    success = check_and_fix_ale()
    
    if success:
        show_next_steps()
    else:
        print("\n✗ Installation failed. Please follow manual steps above.")
        sys.exit(1)