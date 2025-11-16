# 🚁 RL Walkthrough: Stable Baselines3 + Gymnasium

A clean, focused tutorial on reinforcement learning - perfect for a 20-minute presentation. Learn how to create custom Gymnasium environments and train agents using Stable Baselines3.

## 📋 Overview

This project provides a complete walkthrough of building an RL system from scratch:

1. **Custom Gymnasium Environment**: A 2D drone navigation simulator with holes
2. **Sensor System**: 6 equally-spaced sensors detecting obstacles
3. **Continuous Control**: Train agents to control displacement in 2D space
4. **SB3 Integration**: Full implementation using Stable Baselines3 PPO

## 🎯 The Task

Train a drone to navigate to a goal position while avoiding holes in the ground.

- **Agent Control**: Continuous action commands (dx, dy) in [-1, 1], scaled to displacement
- **Sensors**: 6 ray-cast sensors equally spaced around the drone
- **Objective**: Reach the green goal while avoiding black holes
- **Reward**: Distance reduction + survival bonus + goal reward - collision penalty

## 📁 Project Structure

```
RL-walkthrough/
├── requirements.txt                      # Python dependencies
├── README.md                             # This file
├── .gitignore                            # Git ignore rules
│
├── drone_simulator.py                    # Framework-agnostic simulator
├── drone_env.py                          # Gymnasium environment wrapper
│
├── 01_environment_and_training.ipynb     # Part 1: Environment + Training
└── 02_evaluation.ipynb                   # Part 2: Evaluation
```

### Key Design Decisions

- **Notebook-First**: All training happens in interactive notebooks for teaching
- **Separation of Concerns**: `drone_simulator.py` contains pure physics/state logic (framework-agnostic), while `drone_env.py` handles Gymnasium API and reward calculation
- **No VecNormalize**: Removed for stability and simplicity
- **CPU Training**: MPS disabled due to SB3 compatibility issues
- **PPO Only**: Focused on one reliable algorithm

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or navigate to the repository
cd RL-walkthrough

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch the Interactive Tutorial

```bash
# Start with Part 1
jupyter notebook 01_environment_and_training.ipynb

# Or launch Jupyter and navigate to the notebooks
jupyter notebook
```

**What you'll do:**
- 🎮 Part 1: Learn RL concepts, explore the environment, and train a PPO agent
- 📊 Part 2: Evaluate the trained agent and analyze performance

**Perfect for a 20-minute presentation!**

The notebooks include everything:
- ✅ All code to train and evaluate
- ✅ Visualizations and explanations
- ✅ Interactive cells you can modify
- ✅ TensorBoard logging (optional)

## 🔍 Understanding the Code

### Simulator (drone_simulator.py)

Framework-agnostic simulation logic:

```python
class DroneSimulator:
    """Pure simulation without RL dependencies"""

    def reset(self, seed=None):
        # Initialize drone, goal, holes
        return state

    def step(self, action):
        # Update physics, check collisions
        return {'state': state, 'done': done, 'info': info}
```

**Key Features**:
- No RL framework dependencies
- Handles physics, collisions, sensors
- Returns state information only (no rewards)

### Environment (drone_env.py)

Gymnasium wrapper that adds RL-specific logic:

```python
class DroneNavigationEnv(gym.Env):
    """Gymnasium environment wrapper"""

    def reset(self, seed=None):
        state = self.simulator.reset(seed)
        return observation, info

    def step(self, action):
        result = self.simulator.step(action)
        observation = self._state_to_observation(result['state'])
        reward = self._calculate_reward(result['state'], result['info'])
        return observation, reward, terminated, truncated, info
```

**Key Features**:
- **Action Space**: 2D continuous `[dx, dy]` in range [-1, 1], scaled to displacement [-0.3, 0.3]
- **Observation Space**: 8D continuous vector:
  - 6 sensor readings (normalized distances to holes)
  - 2 relative goal position (dx, dy)
- **Reward Function** (defined in `_calculate_reward`):
  ```python
  reward = (distance_improvement) * 10.0  # Progress
  reward += 0.01                           # Survival bonus
  reward += 100.0 if goal_reached         # Success
  reward -= 50.0 if collision             # Penalty
  ```

### Training (in notebooks)

Simple, clean training pipeline in `01_environment_and_training.ipynb`:

```python
# 1. Create environment
env = DummyVecEnv([make_env])

# 2. Create PPO model
model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    device="cpu"
)

# 3. Train
model.learn(total_timesteps=100_000, progress_bar=True)

# 4. Save
model.save("./models/ppo_drone/final_model")
```

All of this is interactive in the notebook with explanations!

## 🎓 Learning Objectives

After completing this walkthrough, you'll understand:

1. **Gymnasium API**
   - How to define action and observation spaces
   - Implementing `reset()` and `step()` methods
   - Designing reward functions and termination conditions

2. **Stable Baselines3**
   - Environment wrappers (Monitor, DummyVecEnv)
   - Creating and training PPO models
   - Model saving/loading

3. **Core RL Concepts**
   - Observations, actions, rewards (the RL loop)
   - Continuous control
   - Reward shaping
   - Policy evaluation

4. **Software Architecture**
   - Separating simulation logic from RL framework
   - Clean environment design
   - Proper abstraction layers

## 🔧 Customization

### Modify Environment Difficulty

Edit parameters in environment creation:

```python
env = DroneNavigationEnv(
    world_size=3.0,       # Increase for larger world (default: 2.0)
    num_holes=4,          # More holes = harder (default: 2)
    hole_radius=0.4,      # Larger holes = harder (default: 0.3)
)
```

### Adjust Reward Function

Modify `_calculate_reward()` in `drone_env.py`:

```python
# Increase progress weight
reward += distance_improvement * 20.0  # Was 10.0

# Add displacement penalty (encourage smaller movements)
reward -= 0.1 * np.linalg.norm(displacement)
```

### Hyperparameter Tuning

Edit hyperparameters in the notebook's PPO cell:

```python
model = PPO(
    learning_rate=3e-4,   # Try 1e-4 or 1e-3
    n_steps=2048,         # Try 1024 or 4096
    batch_size=64,        # Try 128 or 256
    gamma=0.99,           # Discount factor (0.95-0.99)
    ent_coef=0.01,        # Exploration bonus (0.0-0.1)
)
```

Simply modify the values in the notebook cell and re-run!

## 📈 Expected Results

After 100,000 training steps (~15 mins), you should see:

- **Success Rate**: 60-80% (reaching goal without collision)
- **Average Episode Reward**: 50-100
- **Average Episode Length**: 100-200 steps

Training for longer (200k-500k steps) will improve performance further.

## 🐛 Troubleshooting

### Training is slow
- This is normal on CPU (MPS disabled for stability)
- Reduce `--timesteps` for testing
- Expected: ~5-10 it/s on modern CPU

### Agent isn't learning
- Increase training timesteps (try 200k-500k)
- Check TensorBoard logs for learning curves
- Verify environment rewards are reasonable

### "Infinite loop" or hanging during training
- **Fixed!** The codebase includes a fix for infinite loops during environment reset
- If you still experience issues, please report them

### Visualization not showing
- Make sure you're not in headless mode
- Use `render_mode="human"` for visualization
- Check matplotlib backend settings

## 🔄 Recent Improvements

- ✅ Fixed infinite loop bug in environment reset
- ✅ Moved reward calculation from simulator to environment
- ✅ Removed VecNormalize for stability
- ✅ Disabled MPS (Apple Silicon) due to SB3 compatibility
- ✅ Removed SAC - focused on PPO only
- ✅ Cleaned up codebase structure

## 📚 Additional Resources

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Stable Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [Spinning Up in Deep RL](https://spinningup.openai.com/)
- [Reinforcement Learning: An Introduction (Sutton & Barto)](http://incompleteideas.net/book/the-book.html)

## 📝 License

This project is for educational purposes. Feel free to use and modify as needed.

## 🎉 Acknowledgments

- Built with [Gymnasium](https://gymnasium.farama.org/)
- Powered by [Stable Baselines3](https://stable-baselines3.readthedocs.io/)
- Inspired by classic RL environments

---

**Happy Learning!** 🚀
