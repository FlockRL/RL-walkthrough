"""
Training Script for Drone Navigation using Stable Baselines3

This script demonstrates how to:
1. Create a custom Gymnasium environment
2. Wrap it with Stable Baselines3
3. Train a reinforcement learning agent (PPO)
4. Save and evaluate the trained model

Stable Baselines3 is a high-quality implementation of RL algorithms that works
seamlessly with Gymnasium environments.
"""

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
import os

# Import our custom environment
from drone_env import DroneNavigationEnv


def get_device():
    """
    Detect and return the best available device for training.

    Returns:
        Device string: "mps" (Apple Silicon), "cuda" (NVIDIA), or "cpu"

    Note: MPS is currently disabled due to compatibility issues with Stable Baselines3.
    """
    # MPS has known compatibility issues with SB3, so we skip it for now
    if torch.cuda.is_available():
        device = "cuda"
        print("✅ Using CUDA (NVIDIA GPU) for acceleration")
    else:
        device = "cpu"
        print("ℹ️  Using CPU (no GPU acceleration)")
        if torch.backends.mps.is_available():
            print("⚠️  MPS detected but not used (compatibility issues with SB3)")

    return device


def make_env():
    """
    Create and wrap the environment.

    This function creates a single instance of our custom environment
    and wraps it with a Monitor for logging episode statistics.

    The Monitor wrapper automatically tracks:
    - Episode rewards
    - Episode lengths
    - Other useful metrics

    Returns:
        Wrapped environment instance
    """
    env = DroneNavigationEnv(render_mode=None)  # No rendering during training
    env = Monitor(env)  # Wrap with Monitor for logging
    return env


def train_ppo_agent(
        total_timesteps=100_000,
        save_path="./models/ppo_drone",
        tensorboard_log=None):
    """
    Train a PPO agent on the drone navigation task.

    PPO (Proximal Policy Optimization) is a popular RL algorithm that works
    well for continuous control tasks. It's stable, sample-efficient, and
    easy to tune.

    Args:
        total_timesteps: Number of environment steps to train for
        save_path: Path to save the trained model
        tensorboard_log: Optional directory for TensorBoard logging (None disables)

    Returns:
        Trained model
    """
    print("=" * 80)
    print("TRAINING PPO AGENT FOR DRONE NAVIGATION")
    print("=" * 80)

    # ============================================================================
    # Step 1: Create the Environment
    # ============================================================================
    # Stable Baselines3 expects vectorized environments (even if just one env)
    # DummyVecEnv creates a vectorized wrapper around our environment
    print("\n[1/5] Creating environment...")
    env = DummyVecEnv([make_env])

    # ============================================================================
    # Step 2: Normalize Observations and Rewards (Optional but Recommended)
    # ============================================================================
    # NOTE: VecNormalize is disabled due to compatibility issues with MPS/CPU
    # The environment is designed to work well without normalization
    print("[2/5] Skipping VecNormalize (compatibility issues)...")
    # env = VecNormalize(...)  # Disabled for stability

    # ============================================================================
    # Step 3: Create the PPO Model
    # ============================================================================
    # PPO is a policy gradient method that's robust and works well for
    # continuous control tasks like our drone navigation problem
    print("[3/5] Creating PPO model...")

    # Create directories for saving
    os.makedirs(save_path, exist_ok=True)

    # Get device for acceleration
    device = get_device()

    model = PPO(
        policy="MlpPolicy",          # Multi-Layer Perceptron policy
        env=env,                      # Training environment
        learning_rate=3e-4,          # Learning rate for optimizer
        n_steps=2048,                # Number of steps before updating
        batch_size=64,               # Minibatch size for SGD
        n_epochs=10,                 # Number of epochs per update
        gamma=0.99,                  # Discount factor
        gae_lambda=0.95,             # Lambda for GAE (Generalized Advantage Estimation)
        clip_range=0.2,              # Clipping parameter for PPO
        ent_coef=0.0,                # Entropy coefficient (exploration bonus)
        vf_coef=0.5,                 # Value function coefficient in loss
        max_grad_norm=0.5,           # Gradient clipping
        verbose=1,                   # Print training info
        tensorboard_log=tensorboard_log,  # Disable logging unless a path is provided
        device=device                # Use MPS/GPU if available
    )

    # Print model architecture
    print("\nModel Architecture:")
    print(model.policy)

    # ============================================================================
    # Step 4: Train the Model
    # ============================================================================
    print("[4/5] Training PPO model...")
    print("\n" + "=" * 80)
    print("STARTING TRAINING")
    print("=" * 80)
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"This will take approximately {total_timesteps / 2048} updates")
    print("=" * 80 + "\n")

    # This is where the magic happens!
    # The model will learn to navigate the drone through trial and error
    model.learn(
        total_timesteps=total_timesteps,
        progress_bar=True           # Show progress bar
    )

    # ============================================================================
    # Step 5: Save the Final Model
    # ============================================================================
    print("\n[5/5] Saving final model...")
    model.save(f"{save_path}/final_model")

    # Note: VecNormalize stats not saved (not using VecNormalize)

    print(f"Model saved to: {save_path}/final_model")

    return model, env


def evaluate_agent(model_path="./models/ppo_drone/final_model",
                   n_episodes=10,
                   render=True):
    """
    Evaluate a trained agent.

    This function loads a saved model and evaluates its performance over
    multiple episodes.

    Args:
        model_path: Path to the saved model
        n_episodes: Number of episodes to evaluate
        render: Whether to render the environment

    Returns:
        List of episode rewards
    """
    print("=" * 80)
    print("EVALUATING TRAINED AGENT")
    print("=" * 80)

    # Load the trained model
    print(f"\nLoading model from: {model_path}")
    
    # Get device for acceleration
    device = get_device()
    model = PPO.load(model_path, device=device)

    # Create environment
    render_mode = "human" if render else None
    env = DroneNavigationEnv(render_mode=render_mode)
    env = Monitor(env)

    # No VecNormalize needed (not used during training)

    episode_rewards = []
    episode_lengths = []
    successes = []

    print(f"\nRunning {n_episodes} evaluation episodes...\n")

    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False

        while not done:
            # Get action from trained model
            # deterministic=True means use the mean of the policy (no exploration)
            action, _states = model.predict(obs, deterministic=True)

            # Take step in environment
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_reward += reward
            episode_length += 1

            if render:
                env.render()

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        # Check if episode was successful
        success = info.get('success', False)
        successes.append(success)

        print(f"Episode {episode + 1}/{n_episodes}: "
              f"Reward = {episode_reward:.2f}, "
              f"Length = {episode_length}, "
              f"Success = {success}")

    # Print summary statistics
    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)
    print(f"Mean reward: {np.mean(episode_rewards):.2f} +/- {np.std(episode_rewards):.2f}")
    print(f"Mean length: {np.mean(episode_lengths):.2f} +/- {np.std(episode_lengths):.2f}")
    print(f"Success rate: {np.mean(successes) * 100:.1f}%")
    print("=" * 80)

    env.close()

    return episode_rewards


# ============================================================================
# Main Training Script
# ============================================================================
if __name__ == "__main__":
    """
    Main entry point for training.

    You can customize the training by modifying the parameters below.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Train PPO agent for drone navigation")
    parser.add_argument("--timesteps", type=int, default=100_000,
                        help="Total training timesteps (default: 100000)")
    parser.add_argument("--eval", action="store_true",
                        help="Evaluate a trained model instead of training")
    parser.add_argument("--tensorboard-log", type=str, default=None,
                        help="Optional TensorBoard log directory (disabled by default)")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to model for evaluation")
    parser.add_argument("--no-render", action="store_true",
                        help="Don't render during evaluation")

    args = parser.parse_args()

    if args.eval:
        # Evaluation mode
        if args.model_path is None:
            args.model_path = "./models/ppo_drone/final_model"

        evaluate_agent(
            model_path=args.model_path,
            n_episodes=10,
            render=not args.no_render
        )
    else:
        # Training mode
        print(f"\nTraining PPO agent for {args.timesteps:,} timesteps...\n")

        model, env = train_ppo_agent(
            total_timesteps=args.timesteps,
            save_path="./models/ppo_drone",
            tensorboard_log=args.tensorboard_log
        )

        print("\n" + "=" * 80)
        print("TRAINING COMPLETE!")
        print("=" * 80)
        print("\nTo evaluate the trained model, run:")
        print("  python train_agent.py --eval")
        print("=" * 80)
