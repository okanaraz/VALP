"""The ant mazes as goal-conditioned Gymnasium environments.

The simulator side (old ``gym`` + ``mujoco_py``: ``maze_env``, ``maze_env_utils``, ``ant``,
``ant_maze_env``, ``create_maze_env``) is imported only when an environment is built.
:class:`GoalMazeEnv` adapts it to the Gymnasium API, rescales the action box to
[-1, 1] and seeds the goal draw per env.

Environment ids: ``AntMaze1-v1`` (the U-maze, 500-step episodes), ``AntMaze-v1`` (the
four-room maze, 1000 steps), ``AntPush-v1`` and ``AntFall-v1`` (500 steps), plus the
transfer targets of :mod:`hrl.envs.s_maze`. Each has a fixed-goal companion
``...Test-v1``, whose goal is the map's ``'g'``; the training id redraws the goal every
episode.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, Optional, Tuple

import gymnasium as gym
import numpy as np

from . import s_maze

logger = logging.getLogger(__name__)

__all__ = [
    "MAZE_ENVS",
    "GoalMazeEnv",
    "describe",
    "fixed_goal_id",
    "is_maze_env",
    "maze_env_kwargs",
    "episode_horizon",
    "make_maze_vec",
    "register_maze_envs",
]

#: Default maze cell size.
_MAZE_SIZE_SCALING = 4

_AUTO_HORIZON = "auto"

_REWARD_TYPES = ("dense", "sparse")

#: The env whose render context drew last. mujoco_py's EGL backend shares one GL context
#: per GPU, so an env re-binds its own offscreen buffers when another one drew last.
_last_render_owner: Optional["GoalMazeEnv"] = None

_GOAL_MARKER_RGBA = (1.0, 0.0, 0.0, 0.7)

#: The base tasks and their episode lengths.
_TASKS = {"AntMaze": 1000, "AntMaze1": 500, "AntPush": 500, "AntFall": 500}


def _registrations() -> Iterator[Tuple[str, Dict[str, Any]]]:
    for name, max_episode_steps in _TASKS.items():
        for test in ("", "Test"):
            yield f"{name}{test}-v1", {
                "task": name,
                "test": test,
                "fix_goal": bool(test),
                "max_episode_steps": max_episode_steps,
            }


#: Every environment id, mapped to how to build it.
MAZE_ENVS: Dict[str, Dict[str, Any]] = {
    **dict(_registrations()),
    **dict(s_maze.s_maze_registrations()),
}


def is_maze_env(env_id: Optional[str]) -> bool:
    return str(env_id) in MAZE_ENVS


def fixed_goal_id(env_id: str) -> str:
    """The fixed-goal ``...Test-v1`` companion of an id (a test id is returned as is)."""
    spec = MAZE_ENVS[env_id]
    if spec["test"]:
        return env_id
    return f"{spec['task']}Test-v1"


def _horizon_scaling(cfg) -> float:
    """``horizon_scaling`` as a multiplier; ``auto`` is ``maze_size_scaling / 4``."""
    value = _cfg_get(cfg, "horizon_scaling", _AUTO_HORIZON)
    if isinstance(value, str):
        if value.strip().lower() != _AUTO_HORIZON:
            raise ValueError(
                f"horizon_scaling must be {_AUTO_HORIZON!r} or a positive "
                f"number, got {value!r}")
        scaling = float(_cfg_get(cfg, "maze_size_scaling", _MAZE_SIZE_SCALING))
        return scaling / float(_MAZE_SIZE_SCALING)
    ratio = float(value)
    if ratio <= 0:
        raise ValueError(f"horizon_scaling must be positive, got {value!r}")
    return ratio


def episode_horizon(cfg, env_id: str) -> int:
    """The episode length of ``env_id``: its registered horizon times ``horizon_scaling``."""
    spec = MAZE_ENVS[env_id]
    steps = int(round(spec["max_episode_steps"] * _horizon_scaling(cfg)))
    return max(1, steps)


def _create_maze_env(**kwargs):
    from .create_maze_env import create_maze_env
    return create_maze_env(**kwargs)


class _SeededGoalSpace:
    """``gym.spaces.Box.sample()`` of gym 0.10.9, drawn from a given RNG."""

    def __init__(self, box, rng: np.random.RandomState):
        self.low = box.low
        self.high = box.high
        self.shape = box.shape
        self.dtype = box.dtype
        self._rng = rng

    def sample(self) -> np.ndarray:
        high = self.high + (0 if self.dtype.kind == "f" else 1)
        return self._rng.uniform(
            low=self.low, high=high, size=self.low.shape).astype(self.dtype)


class GoalMazeEnv(gym.Env):
    """One of the goal-conditioned ant mazes, as a Gymnasium environment.

    Parameters
    ----------
    task, test, fix_goal:
        As registered; see :data:`MAZE_ENVS`.
    top_down_view:
        ``image_input``: append the flattened 5x5x3 local top-down view to the
        observation and zero the robot's x/y in it.
    maze_size_scaling:
        Maze cell size; None is 4. The success radius stays 1.5.
    reward_type:
        ``"dense"`` (``-0.1 * distance``) or ``"sparse"`` (``-(distance > 1.5)``).
    camera_distance:
        Distance of the top-down render camera; None frames the whole maze.
    """

    metadata = {"render_modes": ["human", "rgb_array", "depth_array"], "render_fps": 5}

    def __init__(
        self,
        *,
        task: str,
        test: str = "",
        fix_goal: bool = False,
        top_down_view: bool = False,
        maze_size_scaling: Optional[float] = None,
        reward_type: str = "dense",
        render_mode: Optional[str] = None,
        camera_distance: Optional[float] = None,
        seed: Optional[int] = None,
    ):
        self.task = task
        self.test = test
        self.render_mode = render_mode
        self._camera_distance = (None if camera_distance is None
                                 else float(camera_distance))
        self._camera_applied = False

        scaling = (_MAZE_SIZE_SCALING if maze_size_scaling is None
                   else float(maze_size_scaling))
        if scaling <= 0:
            raise ValueError(
                f"maze_size_scaling must be positive, got {maze_size_scaling!r}")
        factory = (s_maze.create_s_maze_env if s_maze.is_s_maze_task(task)
                   else _create_maze_env)
        self._goal_env = factory(
            env_name=task,
            top_down_view=top_down_view,
            maze_size_scaling=scaling,
            fix_goal=fix_goal,
            test=test,
        )
        self._maze_env = self._goal_env.env

        if reward_type not in _REWARD_TYPES:
            raise ValueError(
                f"reward_type must be one of {_REWARD_TYPES}; got {reward_type!r}")
        self._goal_env.reward_type = reward_type

        # A per-env goal RNG in place of gym's process-global one.
        self._goal_rng = np.random.RandomState(seed)
        self._goal_env.goal_space = _SeededGoalSpace(
            self._goal_env.goal_space, self._goal_rng)

        goal_dim = int(self._goal_env.goal_dim)
        obs_dim = int(self._maze_env.observation_space.shape[0])
        goal_low, goal_high = self._goal_bounds(goal_dim)
        self.observation_space = gym.spaces.Dict({
            "observation": gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float64),
            "desired_goal": gym.spaces.Box(
                goal_low, goal_high, (goal_dim,), np.float64),
            "achieved_goal": gym.spaces.Box(-np.inf, np.inf, (goal_dim,), np.float64),
        })

        raw_space = self._goal_env.action_space
        self._raw_low = np.asarray(raw_space.low, dtype=np.float64)
        self._raw_high = np.asarray(raw_space.high, dtype=np.float64)
        act_dim = self._raw_low.size
        self.action_space = gym.spaces.Box(-1.0, 1.0, (act_dim,), np.float32)

        self.distance_threshold = float(self._goal_env.distance_threshold)
        self.goal_dim = goal_dim
        self.maze_low = np.asarray(self._goal_env.maze_low, dtype=np.float64)
        self.maze_high = np.asarray(self._goal_env.maze_high, dtype=np.float64)
        self.maze_size_scaling = float(self._maze_env.MAZE_SIZE_SCALING)
        self.maze_structure = self._maze_env.MAZE_STRUCTURE
        self.reward_type = self._goal_env.reward_type
        # The control rate (5 Hz).
        self.metadata = {
            **type(self).metadata,
            "render_fps": int(round(1.0 / self._maze_env.wrapped_env.dt)),
        }
        #: The goal of a ``...Test`` env; None on a training env.
        self.fixed_goal = (np.asarray(self._goal_env.fix_goal_xy, dtype=np.float64)
                           if getattr(self._goal_env, "fix_goal", False) else None)
        if seed is not None:
            self._seed_env(seed)

    def _goal_bounds(self, goal_dim: int) -> Tuple[np.ndarray, np.ndarray]:
        """The maze's bounds, plus AntFall's constant goal height."""
        low = np.asarray(self._goal_env.maze_low, dtype=np.float64)
        high = np.asarray(self._goal_env.maze_high, dtype=np.float64)
        if goal_dim > low.size:
            z = float(self._maze_env.MAZE_SIZE_SCALING) * 0.5 + 0.5
            low = np.concatenate([low, [z]])
            high = np.concatenate([high, [z]])
        return low, high

    def _seed_env(self, seed: int) -> None:
        """Seed the robot's reset noise and the goal draw."""
        seed = int(seed) % 2 ** 32
        self._maze_env.wrapped_env.seed(seed)
        self._goal_rng.seed(seed)

    def _obs(self, raw: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return {
            "observation": np.asarray(raw["observation"], dtype=np.float64),
            "desired_goal": np.asarray(raw["desired_goal"], dtype=np.float64),
            "achieved_goal": np.asarray(raw["achieved_goal"], dtype=np.float64),
        }

    def _metrics(self, obs: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Per-step metrics; the trainer reduces them by their name prefix."""
        distance = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
        return {
            "debug/min_goal_dist": distance,
            "debug/any_success": float(distance < self.distance_threshold),
            "debug/dense_reward": -0.1 * distance,
            "debug/sparse_reward": -float(distance > self.distance_threshold),
        }

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._seed_env(seed)
        obs = self._obs(self._goal_env.reset())
        info = {"success": bool(
            np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])
            < self.distance_threshold)}
        info.update(self._metrics(obs))
        return obs, info

    def _to_env_action(self, action) -> np.ndarray:
        """Map ``[-1, 1]`` affinely onto the robot's action box."""
        a = np.asarray(action, dtype=np.float64)
        a = self._raw_low + 0.5 * (np.clip(a, -1.0, 1.0) + 1.0) * (
            self._raw_high - self._raw_low)
        return np.clip(a, self._raw_low, self._raw_high)

    def step(self, action):
        """Episodes end only at the horizon (``TimeLimit``); reaching the goal is ``success``."""
        raw_obs, reward, done, info = self._goal_env.step(self._to_env_action(action))
        obs = self._obs(raw_obs)
        info = dict(info)
        info["success"] = bool(done)
        info.update(self._metrics(obs))
        return obs, float(reward), False, False, info

    def _maze_center(self) -> Tuple[float, float]:
        structure = self._maze_env.MAZE_STRUCTURE
        scaling = self._maze_env.MAZE_SIZE_SCALING
        x = (len(structure[0]) - 1) / 2 * scaling - self._maze_env._init_torso_x
        y = (len(structure) - 1) / 2 * scaling - self._maze_env._init_torso_y
        return float(x), float(y)

    def _render_viewer(self):
        return self._maze_env.wrapped_env._viewers.get(self.render_mode)

    def _goal_marker_pos(self) -> np.ndarray:
        goal = np.asarray(self._goal_env.goal, dtype=np.float64).ravel()
        if goal.size >= 3:
            return goal[:3].copy()
        z = self._maze_env.MAZE_HEIGHT / 2 * self._maze_env.MAZE_SIZE_SCALING
        return np.array([goal[0], goal[1], z], dtype=np.float64)

    def _add_goal_marker(self, viewer) -> None:
        """Draw the goal as a sphere of the success radius (render only)."""
        from mujoco_py.generated import const

        radius = float(self.distance_threshold)
        del viewer._markers[:]
        viewer.add_marker(
            type=const.GEOM_SPHERE,
            size=np.array([radius, radius, radius]),
            pos=self._goal_marker_pos(),
            rgba=np.array(_GOAL_MARKER_RGBA),
            label="",
        )

    def _frame_camera(self) -> None:
        """Point the render camera straight down at the whole maze."""
        viewer = self._render_viewer()
        if viewer is None:
            return
        structure = self._maze_env.MAZE_STRUCTURE
        longest = max(len(structure), len(structure[0]))
        viewer.cam.distance = (
            self._camera_distance if self._camera_distance is not None
            else 1.1 * longest * self._maze_env.MAZE_SIZE_SCALING)
        viewer.cam.azimuth = 0.0
        viewer.cam.elevation = -90.0
        viewer.cam.lookat[0], viewer.cam.lookat[1] = self._maze_center()
        viewer.cam.lookat[2] = 0.0
        self._camera_applied = True

    def render(self):
        if self.render_mode is None:
            return None
        viewer = self._render_viewer()
        if viewer is None:
            # gym builds the render context on the first render.
            self._maze_env.render(mode=self.render_mode)
            viewer = self._render_viewer()
        global _last_render_owner
        if viewer is not None:
            if _last_render_owner is not self:
                viewer._set_mujoco_buffers()
                _last_render_owner = self
            if not self._camera_applied:
                self._frame_camera()
            self._add_goal_marker(viewer)
        return self._maze_env.render(mode=self.render_mode)

    def close(self):
        global _last_render_owner
        if _last_render_owner is self:
            _last_render_owner = None
        try:
            self._maze_env.wrapped_env.close()
        except Exception:  # noqa: BLE001
            logger.debug("Closing %s's MuJoCo viewers failed", self.task, exc_info=True)


def _make(**kwargs):
    return GoalMazeEnv(**kwargs)


def register_maze_envs() -> None:
    """Register every id in :data:`MAZE_ENVS` with Gymnasium."""
    for env_id, spec in MAZE_ENVS.items():
        if env_id in gym.registry:
            continue
        gym.register(
            id=env_id,
            entry_point="hrl.envs.maze:_make",
            max_episode_steps=spec["max_episode_steps"],
            kwargs={"task": spec["task"], "test": spec["test"],
                    "fix_goal": spec["fix_goal"]},
        )


def maze_env_kwargs(cfg) -> Dict[str, Any]:
    """The `GoalMazeEnv` settings a run takes from the config."""
    return {
        "top_down_view": bool(cfg.image_input),
        "maze_size_scaling": _cfg_get(cfg, "maze_size_scaling", None),
        "reward_type": str(_cfg_get(cfg, "reward_type", "dense")),
    }


def _cfg_get(cfg, key: str, default):
    value = getattr(cfg, key, None)
    return default if value is None else value


def make_maze_vec(cfg, env_id: str, *, num_envs: int, seed: Optional[int] = None,
                  vector_kwargs: Optional[dict] = None, **kwargs):
    """A vector env of ``env_id`` under this config; member ``i`` is seeded ``seed + i``.

    Keyword arguments override the config's env settings.
    """
    from hrl.utils.vec_env import make_vec

    register_maze_envs()
    env_kwargs = {**maze_env_kwargs(cfg), **kwargs}
    env_kwargs.setdefault("max_episode_steps", episode_horizon(cfg, env_id))
    env = make_vec(env_id, num_envs=num_envs, vector_kwargs=vector_kwargs, **env_kwargs)
    if seed is not None:
        env.reset(seed=[int(seed) + i for i in range(num_envs)])
    return env


def _banner_horizon(cfg, env_id: str) -> str:
    registered = int(MAZE_ENVS[env_id]["max_episode_steps"])
    effective = episode_horizon(cfg, env_id)
    if effective == registered:
        return f"{effective} steps"
    return f"{effective} steps   (horizon_scaling, registered {registered})"


def describe(cfg, env_id: str, env=None) -> str:
    """A banner naming the resolved task."""
    spec = MAZE_ENVS[env_id]
    settings = maze_env_kwargs(cfg)
    unwrapped = env.envs[0].unwrapped if env is not None else None
    scaling = (unwrapped.maze_size_scaling if unwrapped is not None
               else settings["maze_size_scaling"] or _MAZE_SIZE_SCALING)

    lines = [
        "ant maze environment (hrl.envs)",
        f"  env id            {env_id}"
        + ("" if spec["test"] else f"   (fixed-goal pass: {fixed_goal_id(env_id)})"),
        f"  task              {spec['task']}, maze_size_scaling {float(scaling):g}",
        f"  horizon           {_banner_horizon(cfg, env_id)}",
        "  goal              " + (
            f"fixed at {getattr(unwrapped, 'fixed_goal', None)}"
            if spec["fix_goal"] else "redrawn every episode"),
        "  reward            " + (
            "-(distance > 1.5)   (evaluation stays dense)"
            if settings["reward_type"] == "sparse"
            else "-0.1 * ||achieved - desired||"),
        f"  observation       "
        f"{'with' if settings['top_down_view'] else 'without'} the 5x5x3 top-down view",
    ]
    return "\n".join(lines)
