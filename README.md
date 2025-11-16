# 🚁 RL Walkthrough: Stable Baselines3 + Gymnasium

A concise, focused tutorial on reinforcement learning - perfect for a 20-minute presentation. Learn how to create custom Gymnasium environments and train agents using Stable Baselines3.

## 📋 Overview

This project provides a complete walkthrough of building an RL system from scratch:

1. **Custom Gymnasium Environment**: A 2D drone navigation simulator with holes
2. **Sensor System**: 6 equally-spaced sensors detecting obstacles
3. **Continuous Control**: Train agents to control velocity in 2D space
4. **SB3 Integration**: Full implementation using Stable Baselines3 algorithms

## 🎯 The Task

Train a drone to navigate to a goal position while avoiding holes in the ground.

- **Agent Control**: Continuous velocity commands (vx, vy)
- **Sensors**: 6 ray-cast sensors equally spaced around the drone
- **Objective**: Reach the green goal while avoiding black holes
- **Reward**: Distance reduction + survival bonus + goal reward - collision penalty

## 📁 Project Structure

```
RL-walkthrough/
├── requirements.txt                      # Python dependencies
├── README.md                             # This file
├── drone_env.py                          # Gymnasium environment
├── train_agent.py                        # Training script with SB3
│
├── 01_environment_and_training.ipynb     # Part 1: Environment + Training
└── 02_evaluation.ipynb                   # Part 2: Evaluation
```

### Notebook Series (Interactive Walkthrough)

**Streamlined for a ~20 minute presentation:**

1. **01_environment_and_training.ipynb**
   - RL basics (states, actions, rewards)
   - Gymnasium environment overview
   - Observation space (sensors, velocity, goal)
   - Action space (continuous control)
   - Reward function design
   - Training with Stable Baselines3 (PPO)
   - Model saving

2. **02_evaluation.ipynb**
   - Loading trained models
   - Visual evaluation (watching the agent)
   - Quantitative metrics (success rate, rewards)
   - Random vs trained comparison

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or navigate to the repository
cd RL-walkthrough

# Install dependencies
pip install -r requirements.txt
```

### 2. Test the Environment

```bash
# Run the environment test (random policy)
python drone_env.py
```

This will open a visualization window showing the drone with random movements.

### 3. Train an Agent

```bash
# Train a PPO agent (default: 100,000 timesteps)
python train_agent.py --algo ppo --timesteps 100000

# Or train a SAC agent
python train_agent.py --algo sac --timesteps 100000
```

Training will:
- Save checkpoints every 10,000 steps to `./models/`
- Log progress to TensorBoard in `./logs/`
- Evaluate the agent every 5,000 steps

### 4. Evaluate a Trained Agent

```bash
# Evaluate the trained PPO agent
python train_agent.py --eval --algo ppo

# Evaluate without rendering (faster)
python train_agent.py --eval --algo ppo --no-render
```

### 5. Interactive Tutorial (Recommended!)

Launch the notebook series for a focused walkthrough:

```bash
# Start with Part 1
jupyter notebook 01_environment_and_training.ipynb

# Or launch Jupyter and navigate to the notebooks
jupyter notebook
```

The 2-part notebook series provides:
- 🎮 Part 1: Core RL concepts, Gymnasium environment, and training with SB3
- 📊 Part 2: Evaluation and performance analysis

**Perfect for a 20-minute presentation!**

## 📊 Monitoring Training

View training progress in TensorBoard:

```bash
tensorboard --logdir ./logs
```

Then open http://localhost:6006 in your browser.

## 🔍 Understanding the Code

### Environment (drone_env.py)

A Gymnasium environment implementing 2D drone navigation:

```python
class DroneNavigationEnv(gym.Env):
    def __init__(self, ...):
        self.action_space = spaces.Box(...)
        self.observation_space = spaces.Box(...)

    def reset(self, seed=None):
        # Initialize episode
        return observation, info

    def step(self, action):
        # Execute action, update physics
        # Calculate reward, check termination
        return obs, reward, terminated, truncated, info
```

**Key Features**:
- **Action Space**: 2D continuous velocity commands `[vx, vy]`
- **Observation Space**: 9D continuous vector
  - 6 sensor readings (hole detection)
  - 2 relative goal position
  - 1 distance to goal
- **Reward Function**: Progress + survival + terminal bonuses

### Training (train_agent.py)

The training script shows how to:

1. **Wrap the environment** for SB3:
```python
env = DummyVecEnv([make_env])
env = VecNormalize(env, norm_obs=True, norm_reward=True)
```

2. **Create a PPO model**:
```python
model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,
    ...
)
```

3. **Train with callbacks**:
```python
model.learn(
    total_timesteps=100_000,
    callback=[eval_callback, checkpoint_callback]
)
```

4. **Save and load models**:
```python
model.save("./models/ppo_drone/final_model")
model = PPO.load("./models/ppo_drone/final_model")
```

## 🎓 Learning Objectives

After completing this walkthrough, you'll understand:

1. **Gymnasium API**
   - How to define action and observation spaces
   - Implementing `reset()` and `step()` methods
   - Designing reward functions and termination conditions

2. **Stable Baselines3**
   - Environment wrappers (Monitor, VecNormalize)
   - Creating and training RL models (PPO)
   - Model saving/loading

3. **Core RL Concepts**
   - Observations, actions, rewards (the RL loop)
   - Continuous control
   - Reward shaping
   - Policy evaluation

## 🔧 Customization

### Modify Environment Difficulty

Edit parameters in `drone_env.py`:

```python
env = DroneNavigationEnv(
    world_size=10.0,      # Increase for larger world
    num_holes=5,          # More holes = harder
    hole_radius=0.5,      # Larger holes = harder
)
```

### Adjust Reward Function

Modify the reward calculation in `step()` method:

```python
# Increase progress weight
reward += distance_improvement * 20.0  # Was 10.0

# Add velocity penalty (encourage slower movement)
reward -= 0.1 * np.linalg.norm(self.drone_vel)
```

### Try Different Algorithms

```bash
# PPO (on-policy, stable)
python train_agent.py --algo ppo

# SAC (off-policy, sample-efficient)
python train_agent.py --algo sac
```

### Hyperparameter Tuning

Edit hyperparameters in `train_agent.py`:

```python
model = PPO(
    learning_rate=3e-4,   # Try 1e-4 or 1e-3
    n_steps=2048,         # Try 1024 or 4096
    batch_size=64,        # Try 128 or 256
    gamma=0.99,           # Discount factor
    ...
)
```

## 📈 Expected Results

After 100,000 training steps, you should see:

- **Success Rate**: 60-80% (reaching goal without collision)
- **Average Reward**: 50-100 per episode
- **Episode Length**: 100-200 steps

Training for longer (200k-500k steps) will improve performance further.

## 🐛 Troubleshooting

### Training is slow
- Reduce `total_timesteps`
- Use `--no-render` during evaluation
- Train on a machine with more CPU cores

### Agent isn't learning
- Increase training timesteps (try 200k-500k)
- Adjust reward function weights
- Try different hyperparameters
- Check TensorBoard logs for issues

### Visualization not showing
- Make sure you have a display available
- Use `render_mode=None` for headless training
- Check matplotlib backend settings

## 📚 Additional Resources

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Stable Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [Spinning Up in Deep RL](https://spinningup.openai.com/)
- [Reinforcement Learning: An Introduction (Sutton & Barto)](http://incompleteideas.net/book/the-book.html)

## 🤝 Contributing

Feel free to:
- Add more complex environments
- Implement additional RL algorithms
- Improve documentation
- Add visualization features

## 📝 License

This project is for educational purposes. Feel free to use and modify as needed.

## 🎉 Acknowledgments

- Built with [Gymnasium](https://gymnasium.farama.org/)
- Powered by [Stable Baselines3](https://stable-baselines3.readthedocs.io/)
- Inspired by classic RL environments

---

Happy Learning! 🚀
