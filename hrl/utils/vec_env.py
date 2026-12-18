"""Helpers for the synchronous vector envs the trainer runs."""

import gymnasium as gym
import numpy as np

__all__ = ["make_vec", "elapsed_steps", "render_members"]


def make_vec(env_id, *, vector_kwargs=None, **kwargs):
    """``gym.make_vec`` with sync vectorization; ``kwargs`` go to every member env."""
    return gym.make_vec(env_id, vectorization_mode="sync",
                        vector_kwargs=dict(vector_kwargs or {}), **kwargs)


def elapsed_steps(env) -> np.ndarray:
    """Steps taken in the current episode by each member env, as ``int32``."""
    values = [member.get_wrapper_attr("_elapsed_steps")
              if hasattr(member, "get_wrapper_attr") else member._elapsed_steps
              for member in env.envs]
    # `TimeLimit._elapsed_steps` is None until the first reset.
    return np.asarray([0 if value is None else value for value in values], dtype=np.int32)


def render_members(env, first_only: bool = False):
    """A frame of every member env, or a single frame of the first one."""
    if first_only:
        return env.envs[0].render()
    return env.render()
