#!/usr/bin/env python3
"""
Smart model loader - automatically finds the best available model
"""

import os
import re
from pathlib import Path


def find_best_model(preferred_path=None, verbose=True):
    """
    Find the best available trained model.
    
    Priority order:
    1. User-specified path (if provided and exists)
    2. models/ppo_tennis_final.zip (completed training)
    3. models/best/best_model.zip (best from evaluation)
    4. models/ppo_tennis_interrupted.zip (interrupted training)
    5. Latest checkpoint by steps (highest number)
    6. Any .zip file in models/
    
    Args:
        preferred_path: Specific model path to try first (without .zip)
        verbose: Print search information
    
    Returns:
        Path to model (without .zip extension), or None if no model found
    """
    
    if verbose:
        print("=" * 60)
        print("SEARCHING FOR TRAINED MODEL")
        print("=" * 60)
    
    # Check if user specified a path
    if preferred_path:
        if os.path.exists(f"{preferred_path}.zip"):
            if verbose:
                print(f"✓ Found user-specified model: {preferred_path}")
            return preferred_path
        else:
            if verbose:
                print(f"✗ User-specified model not found: {preferred_path}.zip")
    
    # Priority 1: Final model (completed training)
    final_path = "models/ppo_tennis_final"
    if os.path.exists(f"{final_path}.zip"):
        if verbose:
            print(f"✓ Found final model: {final_path}.zip")
        return final_path
    
    # Priority 2: Best model from evaluation
    best_path = "models/best/best_model"
    if os.path.exists(f"{best_path}.zip"):
        if verbose:
            print(f"✓ Found best model: {best_path}.zip")
        return best_path
    
    # Priority 3: Interrupted model
    interrupted_path = "models/ppo_tennis_interrupted"
    if os.path.exists(f"{interrupted_path}.zip"):
        if verbose:
            print(f"✓ Found interrupted model: {interrupted_path}.zip")
        return interrupted_path
    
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
            if verbose:
                print(f"✓ Found latest checkpoint: {latest_path}.zip ({latest_steps:,} steps)")
            return latest_path
    
    # Priority 5: Any .zip file in models/
    if os.path.exists("models"):
        for file in os.listdir("models"):
            if file.endswith(".zip"):
                model_path = os.path.join("models", file[:-4])
                if verbose:
                    print(f"✓ Found model: {model_path}.zip")
                return model_path
    
    # No model found
    if verbose:
        print("\n✗ No trained model found!")
        print("\nSearched for:")
        print("  - models/ppo_tennis_final.zip")
        print("  - models/best/best_model.zip")
        print("  - models/ppo_tennis_interrupted.zip")
        print("  - models/ppo_tennis_*_steps.zip")
        print("\nPlease train a model first:")
        print("  python traintennis.py --mode train")
        print("=" * 60)
    
    return None


def list_all_models():
    """List all available models with details."""
    print("\n" + "=" * 60)
    print("AVAILABLE MODELS")
    print("=" * 60)
    
    models_found = False
    
    # Check main models directory
    if os.path.exists("models"):
        # Final model
        if os.path.exists("models/ppo_tennis_final.zip"):
            size = os.path.getsize("models/ppo_tennis_final.zip") / (1024 * 1024)
            print(f"\n✓ Final Model (completed training)")
            print(f"  Path: models/ppo_tennis_final")
            print(f"  Size: {size:.1f} MB")
            models_found = True
        
        # Interrupted model
        if os.path.exists("models/ppo_tennis_interrupted.zip"):
            size = os.path.getsize("models/ppo_tennis_interrupted.zip") / (1024 * 1024)
            print(f"\n✓ Interrupted Model")
            print(f"  Path: models/ppo_tennis_interrupted")
            print(f"  Size: {size:.1f} MB")
            models_found = True
        
        # Best model
        if os.path.exists("models/best/best_model.zip"):
            size = os.path.getsize("models/best/best_model.zip") / (1024 * 1024)
            print(f"\n✓ Best Model (from evaluation)")
            print(f"  Path: models/best/best_model")
            print(f"  Size: {size:.1f} MB")
            models_found = True
        
        # Checkpoints
        checkpoints = []
        for file in os.listdir("models"):
            if file.startswith("ppo_tennis_") and file.endswith("_steps.zip"):
                match = re.search(r'_(\d+)_steps\.zip$', file)
                if match:
                    steps = int(match.group(1))
                    model_path = os.path.join("models", file[:-4])
                    size = os.path.getsize(os.path.join("models", file)) / (1024 * 1024)
                    checkpoints.append((steps, model_path, size))
        
        if checkpoints:
            checkpoints.sort(reverse=True)
            print(f"\n✓ Training Checkpoints ({len(checkpoints)} found)")
            for steps, path, size in checkpoints:
                print(f"  {steps:>9,} steps | {size:5.1f} MB | {os.path.basename(path)}")
            models_found = True
    
    if not models_found:
        print("\nNo models found. Train one with:")
        print("  python traintennis.py --mode train")
    
    print("=" * 60)


def get_model_info(model_path):
    """Get information about a model."""
    if not os.path.exists(f"{model_path}.zip"):
        return None
    
    size_mb = os.path.getsize(f"{model_path}.zip") / (1024 * 1024)
    
    # Try to extract training info from filename
    info = {
        "path": model_path,
        "size_mb": size_mb,
        "type": "unknown"
    }
    
    basename = os.path.basename(model_path)
    
    if "final" in basename:
        info["type"] = "final"
        info["description"] = "Completed training"
    elif "interrupted" in basename:
        info["type"] = "interrupted"
        info["description"] = "Training interrupted by user"
    elif "best_model" in basename:
        info["type"] = "best"
        info["description"] = "Best performing model from evaluation"
    elif "_steps" in basename:
        match = re.search(r'_(\d+)_steps', basename)
        if match:
            steps = int(match.group(1))
            info["type"] = "checkpoint"
            info["steps"] = steps
            info["description"] = f"Checkpoint at {steps:,} steps"
    
    return info


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Find and list trained models")
    parser.add_argument("--list", action="store_true",
                       help="List all available models")
    parser.add_argument("--find", type=str,
                       help="Find specific model or find best available")
    
    args = parser.parse_args()
    
    if args.list:
        list_all_models()
    elif args.find:
        model = find_best_model(args.find if args.find != "auto" else None)
        if model:
            info = get_model_info(model)
            if info:
                print(f"\nModel Info:")
                print(f"  Type: {info['type']}")
                print(f"  Description: {info.get('description', 'N/A')}")
                print(f"  Size: {info['size_mb']:.1f} MB")
    else:
        # Just find best model
        model = find_best_model()
        if model:
            print(f"\nBest available model: {model}")