"""The car-parking task: a kinematic-bicycle car in a flat rectangular arena.

The car starts at rest on a start pad at the left end of the arena and has to reach a
parking pose sampled in a corridor beyond the pad. Observations and goals are
``[x, y, cos(theta), sin(theta), v, delta]`` with ``(x, y)`` the rear axle; a goal has
``v = delta = 0``. Success (position, heading, speed and steering within their
tolerances) ends the episode, and so does leaving the arena. The dense reward is minus
the normalised position and heading error; the sparse reward is -1 on every step the
car is not parked.
"""

import numpy as np

import gymnasium as gym
from gymnasium import spaces


class CarParkFinalEnv(gym.Env):
    #: ``render_fps`` is set per instance to ``1 / dt``.
    metadata = {
        "render_modes": ["rgb_array"],
        "render_fps": 20,
    }

    #: Thickness of the drawn wall (the collision boundary is the interior).
    wall_thickness = 0.2

    #: Start pad, in interior coordinates (centred vertically).
    area_x = 2.0
    start_area_width = 3.0
    start_area_height = 3.0

    #: Cap on rejection-sampling attempts.
    max_sample_attempts = 10000

    def __init__(
        self,
        wheelbase=2.5,
        dt=0.05,
        car_width=1.4,
        maze_width=30.0,
        maze_height=10.0,
        max_velocity=5.0,
        reward_type='dense',
        xy_tolerance=1.0,
        angle_tolerance=0.25,
        velocity_tolerance=10.0,
        steering_tolerance=10.0,
        goal_x_clearance_from_start=None,
        goal_corridor_half_width=4.5,
        corridor_end_margin=None,
        punishment_factor=100.0,
        render_mode=None,
    ):
        # --- car and integrator -------------------------------------------
        self.dt = float(dt)
        self.car_length = float(wheelbase)
        self.car_width = float(car_width)
        self.max_velocity = float(max_velocity)

        # --- arena --------------------------------------------------------
        # Interior extent, walls at x in {0, maze_width} and y in {0, maze_height}.
        self.maze_width = float(maze_width)
        self.maze_height = float(maze_height)

        # --- episode / reward ---------------------------------------------
        self.reward_type = reward_type
        self.punishment_factor = float(punishment_factor)

        # --- parking tolerances -------------------------------------------
        self.xy_tolerance = float(xy_tolerance)
        self.angle_tolerance = float(angle_tolerance)
        self.velocity_tolerance = float(velocity_tolerance)
        self.steering_tolerance = float(steering_tolerance)

        # --- goal sampling ------------------------------------------------
        self.goal_corridor_half_width = float(goal_corridor_half_width)
        # Gap between the start pad and the corridor (default: one car width).
        self.goal_x_clearance_from_start = (
            self.car_width if goal_x_clearance_from_start is None
            else float(goal_x_clearance_from_start)
        )
        # Gap between the far wall and the corridor (default: one car length).
        self.corridor_end_margin = (
            self.car_length if corridor_end_margin is None
            else float(corridor_end_margin)
        )

        # --- spaces -------------------------------------------------------
        self.action_space = spaces.Box(
            low=np.array([-3.0, -1.0], dtype=np.float32),
            high=np.array([3.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Dict(
            dict(
                observation=spaces.Box(-np.inf, np.inf, shape=(6,), dtype="float64"),
                achieved_goal=spaces.Box(-np.inf, np.inf, shape=(6,), dtype="float64"),
                desired_goal=spaces.Box(-np.inf, np.inf, shape=(6,), dtype="float64"),
            )
        )

        # --- rendering ----------------------------------------------------
        self.render_mode = render_mode
        self.metadata = {**type(self).metadata, "render_fps": int(round(1.0 / self.dt))}

        # Filled in by `reset()`.
        self.goal = None

        self._build_walls()
        self._validate_geometry()

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def _build_walls(self):
        """The collidable geometry: the interior rectangle."""
        self.walls = {"bounds": (0.0, self.maze_width, 0.0, self.maze_height)}

    def _corridor_center_y(self):
        """Centre line of the corridor, which is also the start pad's centre."""
        return 0.5 * self.maze_height

    def _start_area_bounds(self):
        """``(xmin, xmax, ymin, ymax)`` of the start pad, centred vertically."""
        y0 = 0.5 * (self.maze_height - self.start_area_height)
        return (
            float(self.area_x),
            float(self.area_x + self.start_area_width),
            float(y0),
            float(y0 + self.start_area_height),
        )

    def _corridor_bounds(self):
        """``(xmin, xmax, ymin, ymax)`` of the goal corridor, clamped to the interior."""
        center_y = self._corridor_center_y()
        xmax = min(self.maze_width, self.maze_width - self.corridor_end_margin)
        xmin = min(self.area_x + self.start_area_width + self.goal_x_clearance_from_start, xmax)
        return (
            float(max(0.0, xmin)),
            float(max(0.0, xmax)),
            float(max(0.0, center_y - self.goal_corridor_half_width)),
            float(min(self.maze_height, center_y + self.goal_corridor_half_width)),
        )

    def _centerline_points(self):
        """``(start_x, center_y, corridor_xmax)`` -- the drawn road's extent."""
        return (
            float(self.area_x + self.start_area_width / 2.0),
            float(self._corridor_center_y()),
            float(self._corridor_bounds()[1]),
        )

    def _validate_geometry(self):
        """Raise if the geometry leaves no room for a start or goal pose."""
        if self.maze_width <= 0.0 or self.maze_height <= 0.0:
            raise ValueError(
                f"maze_width and maze_height are the interior extent and must be "
                f"positive, got {self.maze_width} x {self.maze_height}."
            )

        xmin, xmax, ymin, ymax = self._corridor_bounds()
        length, width = xmax - xmin, ymax - ymin
        if length <= 0.0 or width <= 0.0:
            raise ValueError(
                f"Empty goal corridor {(xmin, xmax, ymin, ymax)}: the start pad ends at "
                f"x={self.area_x + self.start_area_width} and clearance/end-margin "
                f"({self.goal_x_clearance_from_start}, {self.corridor_end_margin}) leave "
                f"nothing inside a {self.maze_width} x {self.maze_height} arena."
            )

        fits = (
            min(length, width) >= self.car_width - 1e-9
            and max(length, width) >= self.car_length - 1e-9
        )
        if not fits:
            raise ValueError(
                f"Goal corridor {length:.3f} x {width:.3f} cannot contain the "
                f"{self.car_length:.3f} x {self.car_width:.3f} car, so no goal pose "
                f"can fit in it. Raise goal_corridor_half_width / maze_height, or "
                f"shrink the car."
            )

        start_xmin, start_xmax, start_ymin, start_ymax = self._start_area_bounds()
        # The car spawns heading along +x.
        if (start_xmin < 0.0 or start_ymin < 0.0 or start_ymax > self.maze_height
                or start_xmax + self.car_length > self.maze_width):
            raise ValueError(
                f"Start pad {(start_xmin, start_xmax, start_ymin, start_ymax)} plus a "
                f"{self.car_length}-long car does not fit inside a "
                f"{self.maze_width} x {self.maze_height} arena."
            )

    # ------------------------------------------------------------------
    # Car footprint and collisions
    # ------------------------------------------------------------------
    @staticmethod
    def _to_world(local_points, xy, theta):
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
        return local_points @ rot.T + np.asarray(xy, dtype=np.float64)

    def _car_footprint_corners(self, xy, theta):
        """The four corners of the car, rear axle at ``xy`` and heading ``theta``.

        The footprint is the local rectangle ``[0, L] x [-W/2, W/2]``, so the
        rear axle sits on its rear edge and the front axle on its front edge.
        """
        half_w = 0.5 * self.car_width
        local = np.array([
            [0.0, half_w],
            [0.0, -half_w],
            [self.car_length, -half_w],
            [self.car_length, half_w],
        ])
        return self._to_world(local, xy, theta)

    def _check_collision(self, state=None):
        """True when a corner of the car footprint leaves the arena."""
        if state is None:
            state = self.state
        points = self._car_footprint_corners((float(state[0]), float(state[1])), float(state[2]))
        xmin, xmax, ymin, ymax = self.walls["bounds"]
        xs, ys = points[:, 0], points[:, 1]
        return bool(
            np.any(xs < xmin) or np.any(xs > xmax)
            or np.any(ys < ymin) or np.any(ys > ymax)
        )

    def _is_valid_xy(self, xy, theta=0.0):
        """Collision-free test for a pose given as position plus heading."""
        state = np.array([xy[0], xy[1], theta, 0.0, 0.0], dtype=np.float64)
        return not self._check_collision(state)

    def _is_pose_in_corridor(self, xy, theta):
        """True when the whole car footprint lies inside the goal corridor."""
        points = self._car_footprint_corners(xy, theta)
        xs, ys = points[:, 0], points[:, 1]
        xmin, xmax, ymin, ymax = self._corridor_bounds()
        return bool(np.all((xs >= xmin) & (xs <= xmax) & (ys >= ymin) & (ys <= ymax)))

    # ------------------------------------------------------------------
    # Dynamics
    # ------------------------------------------------------------------
    @staticmethod
    def _wrap_angle(a):
        return (a + np.pi) % (2 * np.pi) - np.pi

    def _step(self, state, control):
        """One step of the acceleration-controlled kinematic bicycle model.

        Args:
            state: ``[x, y, theta, v, delta]`` -- rear-axle pose, speed and
                normalised steering angle (the physical steer is
                ``(pi/4) * delta``).
            control: ``[a, omega]`` -- acceleration and steering rate.

        Returns:
            The next ``[x, y, theta, v, delta]``. Batch-safe: the trailing axis
            is the state, so leading axes are broadcast.
        """
        x, y, theta, v, delta = (
            state[..., 0], state[..., 1], state[..., 2], state[..., 3], state[..., 4],
        )
        a, omega = control[..., 0], control[..., 1]

        x_next = x + self.dt * v * np.cos(theta)
        y_next = y + self.dt * v * np.sin(theta)
        theta_next = theta + self.dt * v * np.tan(np.pi / 4 * delta) / self.car_length
        v_next = np.clip(v + self.dt * a, -self.max_velocity, self.max_velocity)
        delta_next = np.clip(delta + self.dt * omega, -1.0, 1.0)
        theta_next = self._wrap_angle(theta_next)

        return np.stack([x_next, y_next, theta_next, v_next, delta_next], axis=-1)

    # ------------------------------------------------------------------
    # Observation, reward, termination
    # ------------------------------------------------------------------
    @staticmethod
    def _achieved_from_state(state):
        """The 6-D goal vector a state realises: ``[x, y, cos, sin, v, delta]``."""
        return np.stack([
            state[..., 0],
            state[..., 1],
            np.cos(state[..., 2]),
            np.sin(state[..., 2]),
            state[..., 3],
            state[..., 4],
        ], axis=-1)

    @staticmethod
    def _split_goal(goal):
        """Split a ``(..., 6)`` goal into ``(x, y, cos, sin, v, delta)``."""
        return (
            goal[..., 0], goal[..., 1], goal[..., 2],
            goal[..., 3], goal[..., 4], goal[..., 5],
        )

    def _get_obs(self):
        x, y, theta, v, delta = (
            self.state[..., 0], self.state[..., 1], self.state[..., 2],
            self.state[..., 3], self.state[..., 4],
        )
        return {
            'observation': np.stack([x, y, np.cos(theta), np.sin(theta), v, delta], axis=-1),
            'achieved_goal': self._achieved_from_state(self.state),
            'desired_goal': np.asarray(self.goal, dtype=np.float64).copy(),
        }

    def _success_components(self, achieved_goal, desired_goal):
        """``(xy_dist, angle_dist, vel_dist, steer_dist)``, all non-negative.

        Works on a single ``(6,)`` goal and on batched ``(N, 6)`` goals.
        """
        x_a, y_a, cos_a, sin_a, v_a, delta_a = self._split_goal(achieved_goal)
        x_d, y_d, cos_d, sin_d, v_d, delta_d = self._split_goal(desired_goal)

        xy_dist = np.sqrt((x_a - x_d) ** 2 + (y_a - y_d) ** 2)
        angle_dist = np.abs(self._wrap_angle(np.arctan2(sin_a, cos_a) - np.arctan2(sin_d, cos_d)))
        return xy_dist, angle_dist, np.abs(v_a - v_d), np.abs(delta_a - delta_d)

    def _is_success(self, achieved_goal, desired_goal):
        """Position, heading, speed and steering all within tolerance."""
        xy_dist, angle_dist, vel_dist, steer_dist = self._success_components(
            achieved_goal, desired_goal)
        ok = (
            (xy_dist <= self.xy_tolerance)
            & (angle_dist <= self.angle_tolerance)
            & (vel_dist <= self.velocity_tolerance)
            & (steer_dist <= self.steering_tolerance)
        )
        if isinstance(ok, np.ndarray) and ok.ndim == 0:
            return bool(ok)
        return ok

    def _shaping_distance(self, achieved_goal, desired_goal):
        """RMS of the signed position and heading error, each normalised.

        ``x`` and ``y`` are divided by ``0.8 *`` their own interior extent, the
        heading error by ``pi``.
        """
        x_a, y_a, cos_a, sin_a, _, _ = self._split_goal(achieved_goal)
        x_d, y_d, cos_d, sin_d, _, _ = self._split_goal(desired_goal)

        errors = [x_a - x_d, y_a - y_d,
                  self._wrap_angle(np.arctan2(sin_a, cos_a) - np.arctan2(sin_d, cos_d))]
        scales = [0.8 * self.maze_width, 0.8 * self.maze_height, np.pi]

        normalised = np.stack(errors, axis=-1) / np.asarray(scales)
        return np.sqrt(np.mean(normalised ** 2, axis=-1))

    def _reward_from_distance(self, distance, achieved_goal, desired_goal):
        success = np.asarray(self._is_success(achieved_goal, desired_goal), dtype=np.float64)
        if self.reward_type == "dense":
            return -distance
        if self.reward_type == "sparse":
            return success - 1.0
        raise ValueError(f"Unknown reward_type: {self.reward_type}")

    def compute_reward(self, achieved_goal, desired_goal, info=None):
        """The ``reward_type`` reward of ``achieved_goal`` for ``desired_goal``."""
        achieved_goal = np.asarray(achieved_goal, dtype=np.float64)
        desired_goal = np.asarray(desired_goal, dtype=np.float64)
        distance = self._shaping_distance(achieved_goal, desired_goal)
        return self._reward_from_distance(distance, achieved_goal, desired_goal)

    def debug_info(self, achieved_goal=None, collision=None):
        """Per-step diagnostics in the ``debug/`` namespace."""
        if achieved_goal is None:
            achieved_goal = self._achieved_from_state(self.state)
        if collision is None:
            collision = self._check_collision()
        xy_dist, angle_dist, vel_dist, steer_dist = self._success_components(
            achieved_goal, self.goal)
        success = float(self._is_success(achieved_goal, self.goal))
        return {
            "debug/any_success": success,
            "debug/min_goal_dist": float(xy_dist),
            "debug/min_angle_dist": float(angle_dist),
            "debug/min_speed_dist": float(vel_dist),
            "debug/min_steer_dist": float(steer_dist),
            "debug/any_collision": float(collision),
            # Both rewards, whatever `reward_type` is (crash penalty excluded).
            "debug/dense_reward": -float(
                self._shaping_distance(achieved_goal, self.goal)),
            "debug/sparse_reward": success - 1.0,
        }

    def step(self, control):
        self.state = self._step(self.state, np.asarray(control, dtype=np.float64))
        obs = self._get_obs()

        collision = self._check_collision()
        success = bool(self._is_success(obs["achieved_goal"], self.goal))
        info = {
            "success": success,
            "collision": collision,
            **self.debug_info(obs["achieved_goal"], collision),
        }

        reward = self.compute_reward(obs["achieved_goal"], self.goal, info)
        # The crash penalty applies to the dense reward only.
        if collision and self.reward_type == "dense":
            reward = reward - self.punishment_factor
        reward = float(np.asarray(reward).reshape(-1)[0])

        terminated = bool(success or collision)
        return obs, reward, terminated, False, info

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------
    def _rejection_sample(self, draw, accept, what):
        """Draw until ``accept`` holds; raise after ``max_sample_attempts`` draws."""
        for _ in range(self.max_sample_attempts):
            candidate = draw()
            if accept(candidate):
                return candidate
        raise RuntimeError(
            f"Could not sample {what} in {self.max_sample_attempts} attempts. corridor="
            f"{self._corridor_bounds()}, start_pad={self._start_area_bounds()}, "
            f"car={self.car_length} x {self.car_width}, arena="
            f"{self.maze_width} x {self.maze_height}."
        )

    def _sample_uniform_xy_in_rect(self, xmin, xmax, ymin, ymax):
        return np.array([
            self.np_random.uniform(xmin, xmax),
            self.np_random.uniform(ymin, ymax),
        ], dtype=np.float64)

    def _sample_goal_theta(self):
        """Uniform in ``[-pi, pi]``."""
        return float(self.np_random.uniform(-np.pi, np.pi))

    def _accept_goal_pose(self, pose):
        xy, theta = pose
        return self._is_valid_xy(xy, theta=theta) and self._is_pose_in_corridor(xy, theta)

    def _evaluation_goal_square(self):
        """``(xmin, xmax, ymin, ymax)`` of the evaluation goals: a square as wide as the
        corridor, at its far end."""
        xmin, xmax, ymin, ymax = self._corridor_bounds()
        side = 2.0 * self.goal_corridor_half_width
        return (float(max(xmin, xmax - side)), float(xmax), float(ymin), float(ymax))

    def _sample_goal(self, bounds, what):
        """A collision-free goal pose inside the corridor, with ``(x, y)`` in ``bounds``
        and a uniform heading, as the 6-D goal vector."""
        def draw():
            return self._sample_uniform_xy_in_rect(*bounds), self._sample_goal_theta()

        xy, theta = self._rejection_sample(draw, self._accept_goal_pose, what)
        return np.array([
            float(xy[0]), float(xy[1]),
            float(np.cos(theta)), float(np.sin(theta)),
            0.0, 0.0,
        ], dtype=np.float64)

    def generate_reset_pos(self):
        """A collision-free start position in the start pad."""
        bounds = self._start_area_bounds()
        return self._rejection_sample(
            lambda: self._sample_uniform_xy_in_rect(*bounds), self._is_valid_xy,
            "a start position")

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        """Start the car at rest on the start pad and draw a goal, from
        `_evaluation_goal_square` with ``options={'evaluate': True}``."""
        super().reset(seed=seed)
        options = options or {}

        reset_xy = self.generate_reset_pos()
        # At rest, heading along +x.
        self.state = np.array([reset_xy[0], reset_xy[1], 0.0, 0.0, 0.0], dtype=np.float64)

        if bool(options.get('evaluate', False)):
            self.goal = self._sample_goal(
                self._evaluation_goal_square(), "an evaluation goal pose")
        else:
            self.goal = self._sample_goal(self._corridor_bounds(), "a parking goal pose")

        obs = self._get_obs()
        info = {
            "success": bool(self._is_success(obs["achieved_goal"], self.goal)),
            "collision": self._check_collision(),
        }
        return obs, info

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    #: Colours of a rendered frame.
    palette = {
        "ground": "#f6f6f3",       # inside the walls, off the road
        "curb": "#24272b",         # the wall band
        "asphalt": "#565b62",
        "lane": "#f1f1ec",         # road markings
        "start_zone": "#ffffff",
        "car": "#c1403d",
        "car_edge": "#6d2120",
        "cabin": "#2b2f34",
        "window": "#aac6d6",
        "wheel": "#17191c",
        "headlight": "#ffe9a8",
        "goal": "#2b6ca3",
        "goal_edge": "#12405f",    # darker than the fill, or the dashes vanish
    }

    def _view_extent(self):
        """``(xmin, xmax, ymin, ymax)`` of the area a frame covers."""
        margin = self.wall_thickness + 0.35
        return (-margin, self.maze_width + margin, -margin, self.maze_height + margin)
