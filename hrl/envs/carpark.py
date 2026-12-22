"""The car-parking environment id and its config wiring."""

from typing import Any, Dict

import gymnasium as gym

__all__ = ["car_env_kwargs", "register_car_envs"]


def register_car_envs() -> None:
    """Register ``CarParkFinalRaster-v0`` with Gymnasium. Safe to call repeatedly."""
    if "CarParkFinalRaster-v0" not in gym.registry:
        gym.register(id="CarParkFinalRaster-v0",
                     entry_point="hrl.envs.car_park_raster:CarParkFinalRasterEnv")


def car_env_kwargs(cfg) -> Dict[str, Any]:
    """The car-parking keyword arguments of ``cfg``, for ``gym.make`` and ``gym.make_vec``.

    ``max_episode_steps`` is applied by Gymnasium as a ``TimeLimit``; every other key is
    the ``CarParkFinalEnv`` constructor argument of the same name.
    """
    return dict(
        maze_width=cfg.maze_width,
        maze_height=cfg.maze_height,
        goal_corridor_half_width=cfg.goal_corridor_half_width,
        xy_tolerance=cfg.xy_tolerance,
        angle_tolerance=cfg.angle_tolerance,
        velocity_tolerance=cfg.velocity_tolerance,
        steering_tolerance=cfg.steering_tolerance,
        punishment_factor=cfg.punishment_factor,
        wheelbase=cfg.wheelbase,
        car_width=cfg.car_width,
        dt=cfg.dt,
        max_velocity=cfg.max_velocity,
        goal_x_clearance_from_start=cfg.goal_x_clearance_from_start,
        corridor_end_margin=cfg.corridor_end_margin,
        max_episode_steps=cfg.max_episode_steps,
    )
