# Atari Tennis RL Training

This project trains a Reinforcement Learning agent to play Atari Tennis using Proximal Policy Optimization (PPO).

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- `gymnasium` with Atari environments
- `stable-baselines3` for PPO implementation
- `torch` for neural networks
- Additional tools for logging and visualization

### 2. Verify Installation

Test that the environment loads correctly:

```python
import gymnasium as gym
env = gym.make("ALE/Tennis-v5")
print("Environment loaded successfully!")
```

## Training the Agent

### Quick Start

Train with default settings (1 million timesteps):

```bash
python train_tennis_rl.py --mode train
```

### Custom Training

Train with custom parameters:

```bash
python train_tennis_rl.py --mode train --timesteps 2000000 --lr 0.0001
```

Training parameters:
- `--timesteps`: Total training steps (default: 1,000,000)
- `--lr`: Learning rate (default: 0.00025)

### What Happens During Training

1. **Model Checkpoints**: Saved every 50,000 steps in `models/`
2. **Best Model**: Saved based on evaluation performance in `models/best/`
3. **Logs**: Training logs saved in `logs/` and `tensorboard_logs/`
4. **Progress**: Real-time progress bar showing training statistics

### Monitoring Training

View training progress in TensorBoard:

```bash
tensorboard --logdir tensorboard_logs/
```

Then open http://localhost:6006 in your browser.

## Testing the Agent

### Test Trained Agent

Test with rendering (watch the agent play):

```bash
python train_tennis_rl.py --mode test
```

Test without rendering (faster):

```bash
python train_tennis_rl.py --mode test --no-render
```

### Custom Testing

Test a specific model checkpoint:

```bash
python train_tennis_rl.py --mode test --model models/ppo_tennis_50000_steps --test-episodes 10
```

## Training + Testing

Run both training and testing in sequence:

```bash
python train_tennis_rl.py --mode both
```

## Understanding the Code

### Environment

- **Game**: Atari Tennis (ALE/Tennis-v5)
- **Observation**: 84x84 grayscale images
- **Action Space**: Discrete (18 possible actions)
- **Frame Stacking**: 4 frames stacked for temporal information

### Algorithm: PPO (Proximal Policy Optimization)

PPO is a policy gradient method that:
- Is stable and sample-efficient
- Works well for continuous and discrete action spaces
- Clips updates to prevent large policy changes

### Network Architecture

- **Policy**: CNN (Convolutional Neural Network)
  - Processes 84x84 stacked frames
  - Extracts spatial features
  - Outputs action probabilities

### Key Hyperparameters

```python
learning_rate = 2.5e-4    # How fast the agent learns
n_steps = 128             # Steps per update
batch_size = 256          # Minibatch size
gamma = 0.99              # Discount factor (future reward importance)
clip_range = 0.1          # PPO clipping parameter
ent_coef = 0.01          # Entropy bonus for exploration
```

## File Structure

```
.
├── train_tennis_rl.py      # Main training/testing script
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── models/                 # Saved model checkpoints
│   └── best/              # Best performing model
├── logs/                   # Training logs
└── tensorboard_logs/       # TensorBoard logs
```

## Expected Results

Training for 1 million steps typically takes:
- **CPU**: 6-12 hours
- **GPU**: 1-3 hours

Expected performance:
- **Untrained agent**: Random actions, score near 0
- **After 200k steps**: Learns basic mechanics
- **After 500k steps**: Can rally occasionally
- **After 1M+ steps**: Competitive gameplay

## Tips for Better Training

1. **Use GPU**: Add `--device cuda` if you have NVIDIA GPU
2. **Longer training**: Try 2-5 million steps for better performance
3. **Tune hyperparameters**: Adjust learning rate and batch size
4. **Monitor progress**: Use TensorBoard to watch learning curves
5. **Save often**: Model checkpoints let you resume interrupted training

## Troubleshooting

### "ALE/Tennis-v5 not found"
```bash
pip install gymnasium[atari,accept-rom-license] --upgrade
```

### Out of memory
Reduce batch_size or n_steps in the training script.

### Slow training
- Use a GPU if available
- Reduce total_timesteps for testing
- Decrease save_freq to reduce I/O overhead

## Advanced Usage

### Resume Training

Load a checkpoint and continue training:

```python
from stable_baselines3 import PPO

model = PPO.load("models/ppo_tennis_500000_steps")
model.learn(total_timesteps=500_000)  # Train for 500k more steps
```

### Custom Hyperparameters

Edit the training script to experiment with:
- Different learning rates
- Network architectures
- Reward shaping
- Exploration bonuses

## References

- [Stable-Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [Gymnasium Atari](https://gymnasium.farama.org/environments/atari/)
- [ALE Documentation](https://github.com/mgbellemare/Arcade-Learning-Environment)

## License

This code is provided as-is for educational purposes.