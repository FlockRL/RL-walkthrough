
import numpy as np

class DroneSimulator:
    # Placement constraints
    PLACEMENT_MARGIN = 0.5  # Distance from world edges
    MIN_GOAL_DISTANCE_RATIO = 0.4  # Goal must be 40% of world size away from drone
    MIN_CLEARANCE = 0.5  # Minimum clearance for holes from drone/goal
    GOAL_PLACEMENT_ATTEMPTS = 100  # Max attempts to place goal
    HOLE_PLACEMENT_ATTEMPTS = 50  # Max attempts to place each hole

    def __init__(self, world_size=4.0, num_holes=2, hole_radius=0.3, max_steps=25):
        # Environment parameters
        self.world_size = world_size
        self.num_holes = num_holes
        self.hole_radius = hole_radius
        self.drone_radius = 0.1
        self.max_steps = max_steps

        # Action controls displacement directly
        self.min_displacement = self.drone_radius * 1.5  # 1.5r = 0.15
        self.max_displacement = self.drone_radius * 3.0  # 3r = 0.3

        # Sensor configuration (6 sensors equally spaced around drone)
        self.num_sensors = 6  # 6 sensors provide 360° coverage
        self.sensor_range = self.drone_radius * 3.0  # 3r = 0.3

        # Goal tolerance
        self.goal_tolerance = 0.3

        # State variables (initialized in reset)
        self.drone_pos = None
        self.goal_pos = None
        self.holes = None
        self.current_step = 0
        self.previous_distance = None

        # Random state for reproducibility
        self.np_random = None

    def seed(self, seed=None):
        self.np_random = np.random.RandomState(seed)

    def reset(self, seed=None):
        # Set random seed
        if seed is not None:
            self.seed(seed)
        elif self.np_random is None:
            self.seed(None)

        # Reset step counter
        self.current_step = 0

        # Place drone (away from edges)
        self.drone_pos = self._random_position(margin=self.PLACEMENT_MARGIN)

        # Place goal (ensure it's far from drone)
        min_goal_dist = self.world_size * self.MIN_GOAL_DISTANCE_RATIO
        self.goal_pos = self._place_with_constraint(
            margin=self.PLACEMENT_MARGIN,
            min_dist_from=[(self.drone_pos, min_goal_dist)],
            max_attempts=self.GOAL_PLACEMENT_ATTEMPTS
        )

        # Place holes (keep clear of drone and goal)
        self.holes = []
        for _ in range(self.num_holes):
            hole_pos = self._place_with_constraint(
                margin=self.hole_radius,
                min_dist_from=[
                    (self.drone_pos, self.MIN_CLEARANCE),
                    (self.goal_pos, self.MIN_CLEARANCE)
                ] + [(h, 2 * self.hole_radius) for h in self.holes],
                max_attempts=self.HOLE_PLACEMENT_ATTEMPTS
            )
            if hole_pos is not None:
                self.holes.append(hole_pos)
            # If placement fails, skip this hole (allows fewer holes if needed)

        # Store initial distance for reward calculation
        self.previous_distance = np.linalg.norm(self.goal_pos - self.drone_pos)

        return self.get_state()

    def _random_position(self, margin=0.0):
        """Generate a random position within world bounds with optional margin."""
        return self.np_random.uniform(
            low=margin,
            high=self.world_size - margin,
            size=2
        ).astype(np.float32)

    def _place_with_constraint(self, margin, min_dist_from, max_attempts):
        for attempt in range(max_attempts):
            pos = self._random_position(margin)

            # Check all distance constraints
            if all(np.linalg.norm(pos - other_pos) > min_dist
                   for other_pos, min_dist in min_dist_from):
                return pos

        # Return last attempt if all attempts failed
        return pos

    def step(self, action):
        self.current_step += 1

        # Clip action to valid range [-1.0, 1.0]
        action = np.clip(action, -1.0, 1.0)

        # Clip action magnitude to ensure displacement is between min and max displacement
        # Action magnitude should be in [min_displacement/max_displacement, 1.0]
        # to ensure displacement magnitude is in [min_displacement, max_displacement]
        action_magnitude = np.linalg.norm(action)
        min_action_magnitude = self.min_displacement / self.max_displacement
        
        if action_magnitude > 0:
            # Clip action magnitude to [min_action_magnitude, 1.0]
            if action_magnitude < min_action_magnitude:
                # Scale up to minimum while preserving direction
                action = (action / action_magnitude) * min_action_magnitude
            elif action_magnitude > 1.0:
                # Normalize to unit vector (shouldn't happen after np.clip, but just in case)
                action = action / action_magnitude
        else:
            # If action was zero, keep previous direction or use default
            if hasattr(self, '_last_direction') and np.linalg.norm(self._last_direction) > 0:
                action = self._last_direction * min_action_magnitude
            else:
                # Default: move right
                action = np.array([min_action_magnitude, 0.0], dtype=np.float32)

        # Convert action to displacement (now guaranteed to be in [min_displacement, max_displacement])
        displacement = action * self.max_displacement

        # Remember direction for next time
        final_magnitude = np.linalg.norm(action)
        if final_magnitude > 0:
            self._last_direction = action / final_magnitude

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
        return {
            'drone_pos': self.drone_pos.copy(),
            'goal_pos': self.goal_pos.copy(),
            'holes': [h.copy() for h in self.holes],
            'sensor_readings': self._get_sensor_readings(),
            'distance_to_goal': np.linalg.norm(self.goal_pos - self.drone_pos),
            'current_step': self.current_step
        }

    def _get_sensor_readings(self):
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
        for hole_pos in self.holes:
            distance = np.linalg.norm(self.drone_pos - hole_pos)
            if distance < (self.drone_radius + self.hole_radius):
                return True
        return False

    def _is_goal_reached(self):
        distance = np.linalg.norm(self.drone_pos - self.goal_pos)
        return distance < self.goal_tolerance
