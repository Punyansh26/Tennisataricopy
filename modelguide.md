# Smart Model Selection Guide

## 🎯 What's New?

All testing, watching, and recording scripts now **automatically find the best available model**!

You no longer need to worry about whether training completed, was interrupted, or which checkpoint to use.

---

## 🔍 How It Works

When you run testing/watching/recording, the scripts search in this priority order:

1. **User-specified model** (if you provide `--model` argument)
2. **Final model** (`models/ppo_tennis_final.zip`) - Completed training
3. **Best model** (`models/best/best_model.zip`) - Best from evaluation
4. **Interrupted model** (`models/ppo_tennis_interrupted.zip`) - Ctrl+C during training
5. **Latest checkpoint** - Highest step count (e.g., `ppo_tennis_500000_steps.zip`)

---

## 💡 Usage Examples

### **Scenario 1: Training Completed**
```bash
# Training finished successfully
python traintennis.py --mode train
# Creates: models/ppo_tennis_final.zip

# Test automatically uses final model
python traintennis.py --mode test
# Output: ✓ Found final model: models/ppo_tennis_final.zip
```

### **Scenario 2: Training Interrupted**
```bash
# You pressed Ctrl+C during training at 300k steps
# Creates: models/ppo_tennis_interrupted.zip

# Test automatically uses interrupted model
python traintennis.py --mode test
# Output: ✓ Found interrupted model: models/ppo_tennis_interrupted.zip
```

### **Scenario 3: Only Checkpoints Available**
```bash
# Training saved checkpoints but didn't finish
# Available: ppo_tennis_50000_steps.zip, ppo_tennis_100000_steps.zip

# Test automatically uses latest (highest steps)
python traintennis.py --mode test
# Output: ✓ Found latest checkpoint: models/ppo_tennis_100000_steps.zip (100,000 steps)
```

### **Scenario 4: Manual Model Selection**
```bash
# You want to test a specific checkpoint
python traintennis.py --mode test --model models/ppo_tennis_50000_steps
# Output: ✓ Using specified model: models/ppo_tennis_50000_steps.zip

# Or test the best evaluated model
python traintennis.py --mode test --model models/best/best_model
# Output: ✓ Using specified model: models/best/best_model.zip
```

---

## 🎮 All Commands Work Automatically

### **Testing:**
```bash
# All these automatically find best model
python traintennis.py --mode test
python watch_agent.py
python watch_agent.py --episodes 10
```

### **Recording:**
```bash
# All these automatically find best model
python record_video.py
python record_video.py --episodes 5
python record_video.py --comparison
```

### **Specific Model:**
```bash
# Override automatic selection
python watch_agent.py --model models/ppo_tennis_50000_steps
python record_video.py --model models/best/best_model
```

---

## 📊 Finding Available Models

### **List all models:**
```bash
python model_finder.py --list
```

**Output example:**
```
============================================================
AVAILABLE MODELS
============================================================

✓ Final Model (completed training)
  Path: models/ppo_tennis_final
  Size: 25.3 MB

✓ Best Model (from evaluation)
  Path: models/best/best_model
  Size: 25.3 MB

✓ Interrupted Model
  Path: models/ppo_tennis_interrupted
  Size: 25.3 MB

✓ Training Checkpoints (10 found)
  500,000 steps |  25.3 MB | ppo_tennis_500000_steps
  450,000 steps |  25.3 MB | ppo_tennis_450000_steps
  400,000 steps |  25.3 MB | ppo_tennis_400000_steps
  ...
============================================================
```

### **Find best available:**
```bash
python model_finder.py --find auto
```

---

## 🚨 Error Handling

### **No Model Found:**
```bash
python traintennis.py --mode test
```

**Output:**
```
🔍 Searching for trained model...

⚠ No trained model found!

Searched for:
  1. models/ppo_tennis_final.zip
  2. models/best/best_model.zip
  3. models/ppo_tennis_interrupted.zip
  4. models/ppo_tennis_*_steps.zip

✗ No trained model found!

Please train a model first:
  python traintennis.py --mode train
```

### **Specified Model Doesn't Exist:**
```bash
python watch_agent.py --model models/nonexistent
```

**Output:**
```
🔍 Searching for trained model...
✓ Found final model: models/ppo_tennis_final.zip
(Falls back to best available)
```

---

## 🎓 Best Practices

### **During Training:**
1. **Let it complete** - Final model is saved automatically
2. **Ctrl+C to stop** - Interrupted model is saved
3. **Checkpoints saved** - Every 50,000 steps

### **After Training:**
1. **Test immediately:**
   ```bash
   python traintennis.py --mode test
   ```

2. **Compare models:**
   ```bash
   python watch_agent.py --checkpoints
   ```

3. **Record best performance:**
   ```bash
   python record_video.py
   ```

---

## 📁 Model Files Explained

| File | Description | When Created |
|------|-------------|--------------|
| `ppo_tennis_final.zip` | Completed training | Training finishes normally |
| `ppo_tennis_interrupted.zip` | Training stopped | Ctrl+C pressed |
| `best_model.zip` | Best performer | During evaluation (every 10k steps) |
| `ppo_tennis_*_steps.zip` | Checkpoints | Every 50k steps |

---

## 🎯 Quick Reference

| What You Want | Command |
|---------------|---------|
| **Test best model** | `python traintennis.py --mode test` |
| **Watch best model** | `python watch_agent.py` |
| **List all models** | `python model_finder.py --list` |
| **Test specific model** | `python watch_agent.py --model models/ppo_tennis_100000_steps` |
| **Record video** | `python record_video.py` |
| **Compare all checkpoints** | `python watch_agent.py --checkpoints` |

---

## ✨ Key Benefits

✅ **No manual model selection needed**
✅ **Works even if training interrupted**
✅ **Always uses best available model**
✅ **Clear feedback on which model is used**
✅ **Fallback to checkpoints if needed**
✅ **Override available for specific testing**

---

## 🔧 Troubleshooting

**Q: It's using interrupted model but I want final?**
A: The final model doesn't exist yet. Complete training or specify manually:
```bash
python watch_agent.py --model models/ppo_tennis_final
```

**Q: How do I know which model was used?**
A: All scripts print which model they're using:
```
🔍 Searching for trained model...
✓ Found: models/ppo_tennis_final.zip (completed training)
```

**Q: Can I force it to use a specific checkpoint?**
A: Yes! Use `--model` argument:
```bash
python watch_agent.py --model models/ppo_tennis_250000_steps
```

---

## 🎊 Enjoy Your Agent!

Now you can test/watch/record your agent without worrying about model files!

Just run:
```bash
python watch_agent.py
```

And it will automatically find and use the best model available! 🎾🤖