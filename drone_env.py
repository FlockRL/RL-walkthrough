"""
2D Drone Navigation - Gymnasium Environment Wrapper

This module provides a Gymnasium-compatible environment wrapper for the
DroneSimulator. The simulator is kept separate in drone_simulator.py for
framework independence.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from drone_simulator import DroneSimulator

class DroneNavigationEnv(gym.Env):
    """
    Gymnasium environment wrapper for DroneSimulator.

    This class adapts the DroneSimulator to the Gymnasium API, handling:
    - Action and observation space definitions
    - Gymnasium reset/step signatures
    - Reward calculation (kept separate from simulator for easy experimentation)
    - Rendering

    Observation Space:
        - 6 safety sensors (normalized distances to holes)
        - 2 relative goal position components (dx, dy)
        - 1 distance to goal
        Total: 9-dimensional continuous observation

    Action Space:
        - 2D continuous: (vx, vy) velocity commands in range [-1, 1]

    Reward Function:
        - Progress reward: +10 * distance improvement to goal
        - Survival bonus: +0.01 per step
        - Goal reached: +100
        - Collision penalty: -50
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode=None, world_size=2.0, num_holes=2, hole_radius=0.3):
        """
        Initialize the Gymnasium environment.

        Args:
            render_mode: How to render ('human' or 'rgb_array')
            world_size: Size of the simulation world
            num_holes: Number of holes in the environment
            hole_radius: Radius of each hole
        """
        super().__init__()

        # Create underlying simulator
        self.simulator = DroneSimulator(
            world_size=world_size,
            num_holes=num_holes,
            hole_radius=hole_radius
        )

        # Define action space (Gymnasium requirement)
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32
        )

        # Define observation space (Gymnasium requirement)
        obs_dim = self.simulator.num_sensors + 2 + 1  # sensors + goal + dist
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )

        # Rendering setup
        self.render_mode = render_mode
        self.fig = None
        self.ax = None

    def _state_to_observation(self, state):
        """
        Convert simulator state to Gymnasium observation.

        Args:
            state: State dict from simulator

        Returns:
            numpy array: Observation vector
        """
        # Normalize sensor readings to [0, 1]
        normalized_sensors = state['sensor_readings'] / self.simulator.sensor_range

        # Relative position to goal
        relative_goal = state['goal_pos'] - state['drone_pos']

        # Concatenate observation components
        obs = np.concatenate([
            normalized_sensors,           # 6 sensors
            relative_goal,                # 2 relative goal position
            [state['distance_to_goal']]   # 1 distance
        ]).astype(np.float32)

        return obs

    def reset(self, seed=None, options=None):
        """
        Reset the environment (Gymnasium API).

        Args:
            seed: Random seed
            options: Additional options (unused)

        Returns:
            observation: Initial observation
            info: Info dict
        """
        super().reset(seed=seed)

        # Reset simulator
        state = self.simulator.reset(seed=seed)

        # Convert to observation
        observation = self._state_to_observation(state)

        return observation, {}

    def step(self, action):
        """
        Execute one environment step (Gymnasium API).

        Args:
            action: Action to take

        Returns:
            observation: Next observation
            reward: Reward for this transition
            terminated: Whether episode ended naturally
            truncated: Whether episode was cut off
            info: Additional information
        """
        # Execute simulator step
        result = self.simulator.step(action)

        # Convert state to observation
        observation = self._state_to_observation(result['state'])

        # Calculate reward (moved from simulator to keep it framework-agnostic)
        reward = self._calculate_reward(result['state'], result['info'])

        # Determine terminated vs truncated
        terminated = result['done'] and not result['info'].get('timeout', False)
        truncated = result['done'] and result['info'].get('timeout', False)

        return observation, reward, terminated, truncated, result['info']

    def _calculate_reward(self, state, info):
        """
        Calculate reward for the current transition.

        This is kept in the environment (not simulator) to allow easy experimentation
        with different reward functions.

        Args:
            state: Current state dict from simulator
            info: Info dict from simulator (contains previous_distance)

        Returns:
            float: Reward value
        """
        reward = 0.0

        # Progress reward: positive if getting closer to goal, negative if moving away
        current_distance = state['distance_to_goal']
        previous_distance = info['previous_distance']
        distance_improvement = previous_distance - current_distance
        reward += distance_improvement * 10.0

        # Small survival bonus (encourages staying alive)
        reward += 0.01

        # Bonus rewards for episode outcomes
        if info.get('success', False):
            reward += 100.0  # Goal reached!
        elif info.get('collision', False):
            reward -= 50.0   # Collision penalty

        return reward

    def render(self):
        """
        Render the environment.

        Returns:
            RGB array if render_mode is 'rgb_array', None if 'human'
        """
        if self.render_mode is None:
            return None

        # Get current state
        state = self.simulator.get_state()

        # Create figure if needed
        if self.fig is None:
            self.fig, self.ax = plt.subplots(figsize=(8, 8))
            plt.ion()

        # Clear previous frame
        self.ax.clear()

        # Set up plot
        self.ax.set_xlim(0, self.simulator.world_size)
        self.ax.set_ylim(0, self.simulator.world_size)
        self.ax.set_aspect('equal')
        self.ax.set_title('Drone Navigation Environment')
        self.ax.set_xlabel('X Position')
        self.ax.set_ylabel('Y Position')
        # More visible grid with major and minor lines
        self.ax.grid(True, which='major', alpha=0.5, linewidth=1)
        self.ax.grid(True, which='minor', alpha=0.2, linewidth=0.5)
        self.ax.minorticks_on()

        # Draw holes
        for hole_pos in state['holes']:
            hole = Circle(hole_pos, self.simulator.hole_radius,
                         color='black', alpha=0.7, label='Hole')
            self.ax.add_patch(hole)

        # Draw goal
        goal = Circle(state['goal_pos'], self.simulator.goal_tolerance,
                     color='green', alpha=0.5, label='Goal')
        self.ax.add_patch(goal)

        # Draw drone (semi-transparent to see velocity arrow)
        drone = Circle(state['drone_pos'], self.simulator.drone_radius,
                      color='blue', alpha=0.3, label='Drone')
        self.ax.add_patch(drone)

        # Draw displacement vector - shows where drone will be next step
        if np.linalg.norm(state['drone_vel']) > 0:
            # drone_vel now stores displacement directly (not velocity!)
            displacement = state['drone_vel']

            self.ax.arrow(
                state['drone_pos'][0], state['drone_pos'][1],
                displacement[0], displacement[1],
                head_width=0.06, head_length=0.04, fc='blue', ec='blue',
                alpha=0.8, linewidth=1.5, label='Next Position'
            )

        # Draw sensor rays
        angles = np.linspace(0, 2 * np.pi, self.simulator.num_sensors, endpoint=False)

        for angle, reading in zip(angles, state['sensor_readings']):
            direction = np.array([np.cos(angle), np.sin(angle)])
            end_pos = state['drone_pos'] + direction * reading

            # Color: red if hole nearby, green if clear
            color = 'red' if reading < 1.0 else 'green'
            # Make sensors more visible
            alpha = 0.6 if reading < self.simulator.sensor_range else 0.4
            linewidth = 2

            self.ax.plot(
                [state['drone_pos'][0], end_pos[0]],
                [state['drone_pos'][1], end_pos[1]],
                color=color, alpha=alpha, linewidth=linewidth, zorder=10
            )

        # Add legend
        handles, labels = self.ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        self.ax.legend(by_label.values(), by_label.keys(), loc='upper right')

        # Add info text
        info_text = f'Step: {state["current_step"]}/{self.simulator.max_steps}\n'
        info_text += f'Distance to goal: {state["distance_to_goal"]:.2f}'
        self.ax.text(0.02, 0.98, info_text, transform=self.ax.transAxes,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        if self.render_mode == "human":
            plt.pause(0.001)
            plt.draw()
            return None
        elif self.render_mode == "rgb_array":
            # Use the most compatible method across backends
            self.fig.canvas.draw()

            # Get buffer as string and convert to numpy array
            img_str, (width, height) = self.fig.canvas.print_to_buffer()
            img = np.frombuffer(img_str, dtype=np.uint8).reshape((height, width, 4))

            # Convert RGBA to RGB
            return img[:, :, :3]

    def close(self):
        """Clean up resources."""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None
