# Quick Start Guide - Atari Tennis RL Training

## Installation (Run this first!)

```bash
# Install all dependencies
pip install gymnasium[atari,accept-rom-license] stable-baselines3 torch tensorboard matplotlib opencv-python ale-py

# Or use the requirements file
pip install -r requirements.txt
```

## Usage

### 1. Test Your Setup
```bash
python demo_environment.py
```

This will:
- ✓ Verify environment loads correctly
- ✓ Show the action space (18 actions)
- ✓ Run a random agent to show baseline performance (~-21 score)

### 2. Train an Agent
```bash
# Quick training (1M steps, ~1-3 hours on GPU)
python train_tennis_rl.py --mode train

# Longer training for better performance (2M steps)
python train_tennis_rl.py --mode train --timesteps 2000000

# Custom learning rate
python train_tennis_rl.py --mode train --lr 0.0001
```

### 3. Monitor Training (Optional)
Open a new terminal:
```bash
tensorboard --logdir tensorboard_logs/
```
Then visit http://localhost:6006

### 4. Test Your Trained Agent
```bash
# Watch the agent play (with rendering)
python train_tennis_rl.py --mode test

# Test without rendering (faster)
python train_tennis_rl.py --mode test --no-render

# Test for more episodes
python train_tennis_rl.py --mode test --test-episodes 10
```

### 5. All-in-One: Train and Test
```bash
python train_tennis_rl.py --mode both
```

## What to Expect

### Training Progress
- **0-200k steps**: Agent learns basic controls, might score -15 to -10
- **200k-500k steps**: Learns to hit ball occasionally, score -5 to 0
- **500k-1M steps**: Can rally with opponent, score 0 to +10
- **1M+ steps**: Competitive gameplay, score +10 to +20

### Output Files
- `models/ppo_tennis_*.zip` - Model checkpoints (every 50k steps)
- `models/best/best_model.zip` - Best performing model
- `logs/` - Training statistics
- `tensorboard_logs/` - Visualization data
- `training_progress.png` - Training curve plot

## Command Line Options

### Training Options
- `--timesteps N` - Total training steps (default: 1,000,000)
- `--lr RATE` - Learning rate (default: 0.00025)

### Testing Options
- `--model PATH` - Path to model file (default: models/ppo_tennis_final)
- `--test-episodes N` - Number of test episodes (default: 5)
- `--no-render` - Disable rendering (faster testing)

## Troubleshooting

### "Module not found" errors
```bash
pip install gymnasium[atari,accept-rom-license] stable-baselines3 torch
```

### Out of memory during training
Edit `train_tennis_rl.py` and reduce:
- `batch_size = 128` (line ~82)
- `n_steps = 64` (line ~79)

### Training too slow
- Use GPU: Install CUDA and PyTorch with GPU support
- Reduce `total_timesteps` for testing: `--timesteps 100000`
- Increase `save_freq` to reduce disk I/O

### Can't see the agent playing
Make sure you didn't use `--no-render` flag when testing.

## Performance Tips

1. **GPU Training**: 3-5x faster than CPU
2. **Batch Size**: Larger = faster but needs more memory
3. **Parallel Envs**: Can speed up training (advanced)
4. **Hyperparameters**: Tune learning rate and entropy coefficient

## What's Happening Behind the Scenes?

1. **Environment**: Atari Tennis game via Gymnasium
2. **Preprocessing**: 84x84 grayscale frames, 4-frame stacking
3. **Algorithm**: PPO (Proximal Policy Optimization)
4. **Network**: CNN processes images → outputs action probabilities
5. **Training**: Agent plays, collects experience, updates policy
6. **Evaluation**: Periodic testing to save best model

## Next Steps

- Try different Atari games: Change "ALE/Tennis-v5" in code
- Tune hyperparameters for better performance
- Implement reward shaping
- Add curriculum learning
- Try other algorithms (DQN, A2C, etc.)

## Questions?

Check the full README.md for detailed explanations!