"""
2D Drone Navigation Simulator

Core simulation logic for drone navigation with obstacle avoidance.
This module is framework-agnostic and can be used independently or with
various RL frameworks (Gymnasium, custom, etc.).
"""

import numpy as np


class DroneSimulator:
    """
    Core 2D drone navigation simulator.

    This class handles all simulation logic without any RL framework dependencies.
    It can be used standalone or wrapped by various RL frameworks.

    The simulator manages:
    - Drone physics (position, velocity)
    - Environment obstacles (holes)
    - Goal position
    - Collision detection
    - Sensor readings
    - Episode termination conditions

    Note: Reward calculation is NOT handled here - it's the responsibility of
    the RL environment wrapper to maintain framework independence.
    """

    def __init__(self, world_size=2.0, num_holes=2, hole_radius=0.3):
        """
        Initialize the drone simulator.

        Args:
            world_size: Size of the square world (world_size x world_size)
            num_holes: Number of holes to place in the environment
            hole_radius: Radius of each hole
        """
        # Environment parameters
        self.world_size = world_size
        self.num_holes = num_holes
        self.hole_radius = hole_radius
        self.drone_radius = 0.1  # Small drone
        self.max_steps = 500

        # Action controls displacement directly (not velocity!)
        self.min_displacement = self.drone_radius * 1.5  # 1.5r = 0.15
        self.max_displacement = self.drone_radius * 3.0  # 3r = 0.3

        # Sensor configuration
        self.num_sensors = 6
        self.sensor_range = self.drone_radius * 3.0  # 3r = 0.3

        # Goal tolerance
        self.goal_tolerance = 0.3  # Smaller target

        # State variables (initialized in reset)
        self.drone_pos = None
        self.drone_vel = None
        self.goal_pos = None
        self.holes = None
        self.current_step = 0
        self.previous_distance = None

        # Random state for reproducibility
        self.np_random = None

    def seed(self, seed=None):
        """
        Set random seed for reproducibility.

        Args:
            seed: Random seed value
        """
        self.np_random = np.random.RandomState(seed)

    def reset(self, seed=None):
        """
        Reset the simulator to initial state.

        Args:
            seed: Random seed for this episode

        Returns:
            dict: Initial state information
        """
        # Set random seed
        if seed is not None:
            self.seed(seed)
        elif self.np_random is None:
            self.seed(None)

        # Reset step counter
        self.current_step = 0

        # Initialize drone position (away from edges)
        self.drone_pos = self.np_random.uniform(
            low=0.5,
            high=self.world_size - 0.5,
            size=2
        ).astype(np.float32)

        # Initialize with zero velocity
        self.drone_vel = np.zeros(2, dtype=np.float32)

        # Place goal (ensure it's far from start)
        max_attempts = 100
        for attempt in range(max_attempts):
            self.goal_pos = self.np_random.uniform(
                low=0.5,
                high=self.world_size - 0.5,
                size=2
            ).astype(np.float32)

            # Scale minimum distance with world size
            min_goal_dist = self.world_size * 0.4  # 40% of world size
            if np.linalg.norm(self.goal_pos - self.drone_pos) > min_goal_dist:
                break
        # If we couldn't place goal after max_attempts, just use the last position

        # Randomly place holes
        self.holes = []
        min_clearance = 0.5  # Reduced from 0.8 to avoid impossible placements
        max_hole_attempts = 50  # Maximum attempts per hole

        for hole_num in range(self.num_holes):
            hole_placed = False
            for attempt in range(max_hole_attempts):
                hole_pos = self.np_random.uniform(
                    low=self.hole_radius,
                    high=self.world_size - self.hole_radius,
                    size=2
                )

                # Ensure hole doesn't overlap with drone or goal
                drone_dist = np.linalg.norm(hole_pos - self.drone_pos)
                goal_dist = np.linalg.norm(hole_pos - self.goal_pos)

                # Also check distance from other holes
                too_close_to_other_holes = False
                for other_hole in self.holes:
                    if np.linalg.norm(hole_pos - other_hole) < 2 * self.hole_radius:
                        too_close_to_other_holes = True
                        break

                if (drone_dist > min_clearance and
                    goal_dist > min_clearance and
                    not too_close_to_other_holes):
                    self.holes.append(hole_pos)
                    hole_placed = True
                    break

            # If we couldn't place this hole after max_attempts, skip it
            # This prevents infinite loops while still trying to place holes
            if not hole_placed and len(self.holes) == 0:
                # If we couldn't place even one hole, place one anyway (relaxed constraints)
                hole_pos = self.np_random.uniform(
                    low=self.hole_radius + 0.3,
                    high=self.world_size - self.hole_radius - 0.3,
                    size=2
                )
                self.holes.append(hole_pos)

        # Store initial distance for reward calculation
        self.previous_distance = np.linalg.norm(self.goal_pos - self.drone_pos)

        return self.get_state()

    def step(self, action):
        """
        Execute one simulation step.

        Args:
            action: numpy array [dx, dy] - displacement commands in range [-1, 1]
                    Action is scaled to produce displacement between min and max

        Returns:
            dict: State information including:
                - state: Current state dict
                - done: Whether episode is complete
                - info: Additional information (includes previous_distance for reward calc)
        """
        self.current_step += 1

        # Clip action to valid range
        action = np.clip(action, -1.0, 1.0)

        # Convert action to displacement
        displacement = action * self.max_displacement

        # Enforce minimum displacement - drone must ALWAYS move
        disp_magnitude = np.linalg.norm(displacement)
        if disp_magnitude < self.min_displacement:
            if disp_magnitude > 0:
                # Scale up to minimum displacement while keeping direction
                displacement = (displacement / disp_magnitude) * self.min_displacement
            else:
                # If action was zero, keep previous direction or use default
                if hasattr(self, '_last_direction') and np.linalg.norm(self._last_direction) > 0:
                    displacement = self._last_direction * self.min_displacement
                else:
                    # Default: move right
                    displacement = np.array([self.min_displacement, 0.0], dtype=np.float32)

        # Remember direction for next time
        if disp_magnitude > 0:
            self._last_direction = displacement / np.linalg.norm(displacement)

        # Store displacement as velocity for rendering (displacement per unit time)
        self.drone_vel = displacement  # Used by renderer

        # Update position directly with displacement
        self.drone_pos = self.drone_pos + displacement

        # Keep drone within world boundaries
        self.drone_pos = np.clip(self.drone_pos, 0, self.world_size)

        # Store previous distance for reward calculation (done in env)
        current_distance = np.linalg.norm(self.goal_pos - self.drone_pos)
        info = {'previous_distance': self.previous_distance}
        self.previous_distance = current_distance

        # Check termination conditions
        done, term_info = self._check_done()
        info.update(term_info)

        return {
            'state': self.get_state(),
            'done': done,
            'info': info
        }

    def _check_done(self):
        """
        Check if episode should terminate.

        Returns:
            tuple: (done, info_dict)
        """
        info = {}

        # Check goal reached
        if self._is_goal_reached():
            info['success'] = True
            return True, info

        # Check collision with holes
        if self._check_collision_with_holes():
            info['success'] = False
            info['collision'] = True
            return True, info

        # Check max steps
        if self.current_step >= self.max_steps:
            info['success'] = False
            info['timeout'] = True
            return True, info

        # Episode continues
        info['success'] = False
        return False, info

    def get_state(self):
        """
        Get current simulator state.

        Returns:
            dict: Complete state information
        """
        return {
            'drone_pos': self.drone_pos.copy(),
            'drone_vel': self.drone_vel.copy(),
            'goal_pos': self.goal_pos.copy(),
            'holes': [h.copy() for h in self.holes],
            'sensor_readings': self._get_sensor_readings(),
            'distance_to_goal': np.linalg.norm(self.goal_pos - self.drone_pos),
            'current_step': self.current_step
        }

    def _get_sensor_readings(self):
        """
        Get readings from sensors around the drone.

        Returns:
            numpy array: Sensor readings (distances to nearest holes)
        """
        sensor_readings = np.zeros(self.num_sensors)
        angles = np.linspace(0, 2 * np.pi, self.num_sensors, endpoint=False)

        for i, angle in enumerate(angles):
            direction = np.array([np.cos(angle), np.sin(angle)])
            min_distance = self.sensor_range

            for hole_pos in self.holes:
                to_hole = hole_pos - self.drone_pos
                distance_along_ray = np.dot(to_hole, direction)

                if distance_along_ray > 0:
                    perpendicular_dist = np.linalg.norm(
                        to_hole - distance_along_ray * direction
                    )

                    if perpendicular_dist < self.hole_radius:
                        distance_to_hole_edge = distance_along_ray - self.hole_radius
                        if distance_to_hole_edge < min_distance and distance_to_hole_edge > 0:
                            min_distance = distance_to_hole_edge

            # Store the minimum distance for this sensor
            sensor_readings[i] = min_distance

        return sensor_readings

    def _check_collision_with_holes(self):
        """
        Check if drone has collided with any hole.

        Returns:
            bool: True if collision detected
        """
        for hole_pos in self.holes:
            distance = np.linalg.norm(self.drone_pos - hole_pos)
            if distance < (self.drone_radius + self.hole_radius):
                return True
        return False

    def _is_goal_reached(self):
        """
        Check if drone has reached the goal.

        Returns:
            bool: True if goal reached
        """
        distance = np.linalg.norm(self.drone_pos - self.goal_pos)
        return distance < self.goal_tolerance
