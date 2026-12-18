"""Reading the members of a (sync) vector env."""

import numpy as np

__all__ = ["elapsed_steps", "episode_limit", "render_members"]


def elapsed_steps(env) -> np.ndarray:
    """Steps taken in the current episode by each member, as ``int32``."""
    values = [member.get_wrapper_attr("_elapsed_steps") for member in env.envs]
    # `TimeLimit._elapsed_steps` is None until the first reset.
    return np.asarray([0 if value is None else value for value in values], dtype=np.int32)


def episode_limit(env):
    """The members' ``max_episode_steps``."""
    return env.envs[0].spec.max_episode_steps


def render_members(env, first_only: bool = False):
    """Render every member (a tuple of frames), or only member 0 (one frame)."""
    if not first_only:
        return env.render()
    return env.envs[0].render()
