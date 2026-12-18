"""Replay buffers: low-level transitions and high-level segments."""

import pickle
from typing import NamedTuple

import jax.tree_util as tree
import numpy as np


class Experience(NamedTuple):
    """A batch of low-level transitions, which train the encoder and latent dynamics."""
    obs: np.ndarray
    action: np.ndarray
    next_obs: np.ndarray


class HighLevelExperience(NamedTuple):
    """A batch of high-level segments.

    ``start_obs`` and ``final_obs`` are the observation with the desired goal appended,
    ``start_goal`` the displacement the high level chose at the start, ``reward`` the
    summed environment reward and ``done`` whether the env terminated in the segment.
    """
    start_obs: np.ndarray
    start_goal: np.ndarray
    reward: np.ndarray
    done: np.ndarray
    final_obs: np.ndarray


class ReplayBuffer:
    """A fixed-capacity ring buffer holding one array per field of ``example``.

    ``example`` is a NamedTuple of unbatched arrays giving each field's shape and dtype.
    """

    def __init__(self, example, size: int, seed: int = 0) -> None:
        leaves, self.treedef = tree.tree_flatten(example)
        self.buffers = tuple(np.empty((size, *leaf.shape), dtype=leaf.dtype)
                             for leaf in leaves)
        self.rng = np.random.default_rng(seed)
        self.max_len = size
        self.len = 0
        self.ptr = 0

    def add_batch(self, samples) -> None:
        leaves = self.treedef.flatten_up_to(samples)
        batch_size = leaves[0].shape[0]
        assert batch_size <= self.max_len and all(leaf.shape[0] == batch_size for leaf in leaves)

        start, end = self.ptr, self.ptr + batch_size
        if end > self.max_len:
            # Wrap around.
            split, remain = self.max_len - start, end - self.max_len
            for leaf, buf in zip(leaves, self.buffers):
                buf[start:] = leaf[:split]
                buf[:remain] = leaf[split:]
        else:
            for leaf, buf in zip(leaves, self.buffers):
                buf[start:end] = leaf

        self.len = min(self.len + batch_size, self.max_len)
        self.ptr = (self.ptr + batch_size) % self.max_len

    def sample(self, size: int):
        indices = self.rng.integers(0, self.len, size=size)
        leaves = tuple(np.take(buf, indices, axis=0) for buf in self.buffers)
        return tree.tree_unflatten(self.treedef, leaves)

    def save(self, path) -> None:
        """Pickle the filled part of the buffer with its pointers."""
        leaves = tuple(buf[:self.len] for buf in self.buffers)
        with open(path, "wb") as f:
            pickle.dump({"leaves": leaves, "len": int(self.len), "ptr": int(self.ptr),
                         "max_len": int(self.max_len)}, f)

    @classmethod
    def _from_leaves(cls, leaves, size):
        """An empty buffer of capacity ``size`` shaped like the saved ``leaves``."""
        raise NotImplementedError

    @classmethod
    def load(cls, path: str):
        """A buffer written by :meth:`save`."""
        with open(path, "rb") as f:
            payload = pickle.load(f)
        leaves, saved_len = tuple(payload["leaves"]), int(payload["len"])
        obj = cls._from_leaves(leaves, max(int(payload["max_len"]), saved_len, 1))
        for i, (src, dst) in enumerate(zip(leaves, obj.buffers)):
            if src.shape[1:] != dst.shape[1:]:
                raise ValueError(
                    f"Replay leaf {i} shape mismatch when loading '{path}': "
                    f"saved {src.shape}, expected {dst.shape}")
            dst[:saved_len] = src
        obj.len = saved_len
        obj.ptr = int(payload["ptr"]) % obj.max_len
        return obj


class ExperienceReplayBuffer(ReplayBuffer):
    """Low-level transitions (:class:`Experience`)."""

    def __init__(self, obs_dim: int, act_dim: int, size: int, seed: int = 0) -> None:
        example = Experience(
            obs=np.zeros(obs_dim, dtype=np.float32),
            action=np.zeros(act_dim, dtype=np.float32),
            next_obs=np.zeros(obs_dim, dtype=np.float32),
        )
        super().__init__(example, size, seed)

    @classmethod
    def _from_leaves(cls, leaves, size):
        obs, action, _ = leaves
        return cls(obs_dim=obs.shape[-1], act_dim=action.shape[-1], size=size)


class HighLevelReplayBuffer(ReplayBuffer):
    """High-level segments (:class:`HighLevelExperience`).

    ``high_obs_dim`` is the size of an observation with the desired goal appended.
    """

    def __init__(self, high_obs_dim: int, subgoal_dim: int, size: int, seed: int = 0) -> None:
        example = HighLevelExperience(
            start_obs=np.zeros(high_obs_dim, dtype=np.float32),
            start_goal=np.zeros(subgoal_dim, dtype=np.float32),
            reward=np.zeros((), dtype=np.float32),
            done=np.zeros((), dtype=np.bool_),
            final_obs=np.zeros(high_obs_dim, dtype=np.float32),
        )
        super().__init__(example, size, seed)

    @classmethod
    def _from_leaves(cls, leaves, size):
        start_obs, start_goal = leaves[:2]
        return cls(high_obs_dim=start_obs.shape[-1], subgoal_dim=start_goal.shape[-1],
                   size=size)
