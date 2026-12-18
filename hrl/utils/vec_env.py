"""Vector-env helpers."""

import numpy as np


def elapsed_steps(env) -> np.ndarray:
    """Steps taken in the current episode by each member of a sync vector env."""
    values = [member.get_wrapper_attr("_elapsed_steps") for member in env.envs]
    # `TimeLimit._elapsed_steps` is None until the first reset.
    return np.asarray([0 if value is None else value for value in values], dtype=np.int32)
