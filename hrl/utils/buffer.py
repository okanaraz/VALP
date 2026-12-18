import pickle
from typing import NamedTuple, Optional

import jax.tree_util as tree
import numpy as np
from jax import ShapeDtypeStruct


class Experience(NamedTuple):
    obs: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    done: np.ndarray
    next_obs: np.ndarray
    desired_goal: np.ndarray

    @staticmethod
    def create_example(obs_dim: int, action_dim: int, desired_goal_dim: int):
        return Experience(
            obs=np.zeros((obs_dim,), dtype=np.float32),
            action=np.zeros((action_dim,), dtype=np.float32),
            reward=np.zeros((), dtype=np.float32),
            next_obs=np.zeros((obs_dim,), dtype=np.float32),
            done=np.zeros((), dtype=np.bool_),
            desired_goal=np.zeros((desired_goal_dim,), dtype=np.float32),
        )

    @staticmethod
    def create(obs, action, reward, terminated, next_obs, desired_goal):
        return Experience(obs=obs, action=action, reward=reward, done=terminated,
                          next_obs=next_obs, desired_goal=desired_goal)


class HighLevelExperience(NamedTuple):
    """One high-level segment of ``k`` low-level steps."""
    start_obs: np.ndarray       # [high_obs_dim]: observation + desired goal
    start_goal: np.ndarray      # [subgoal_dim]: the displacement
    reward: np.ndarray
    done: np.ndarray
    final_obs: np.ndarray       # [high_obs_dim]
    state_arr: np.ndarray       # [k, obs_dim]
    action_arr: np.ndarray      # [k, low_action_dim]
    segment_length: np.ndarray

    @staticmethod
    def create_example(obs_dim: int, subgoal_dim: int, subgoal_update_frequency: int,
                       low_action_dim: int, high_obs_dim: int):
        k = subgoal_update_frequency
        return HighLevelExperience(
            start_obs=np.zeros((high_obs_dim,), dtype=np.float32),
            start_goal=np.zeros((subgoal_dim,), dtype=np.float32),
            reward=np.zeros((), dtype=np.float32),
            done=np.zeros((), dtype=np.bool_),
            final_obs=np.zeros((high_obs_dim,), dtype=np.float32),
            state_arr=np.zeros((k, obs_dim), dtype=np.float32),
            action_arr=np.zeros((k, low_action_dim), dtype=np.float32),
            segment_length=np.zeros((), dtype=np.int32),
        )


class _ReplayBuffer:
    """A ring buffer of NamedTuple samples, one preallocated array per field."""

    def __init__(self, example, size: int, seed: int = 0) -> None:
        spec = tree.tree_map(lambda x: ShapeDtypeStruct(x.shape, x.dtype), example)
        leaves, treedef = tree.tree_flatten(spec)
        self.buffers = tuple(np.empty((size, *sd.shape), dtype=sd.dtype) for sd in leaves)
        self.treedef = treedef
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
        leaves = tuple(buf[:self.len] for buf in self.buffers)
        with open(path, "wb") as f:
            pickle.dump({"leaves": leaves, "len": int(self.len), "ptr": int(self.ptr),
                         "max_len": int(self.max_len)}, f)

    @classmethod
    def load(cls, path: str):
        with open(path, "rb") as f:
            payload = pickle.load(f)
        leaves = tuple(payload["leaves"])
        obj = cls._from_leaves(leaves, payload["max_len"])
        for i, (src, dst) in enumerate(zip(leaves, obj.buffers)):
            if src.shape[1:] != dst.shape[1:]:
                raise ValueError(f"replay leaf {i} shape mismatch when loading '{path}': "
                                 f"saved {src.shape}, expected {dst.shape}")
            dst[:payload["len"]] = src
        obj.len = payload["len"]
        obj.ptr = payload["ptr"] % obj.max_len
        return obj

    def __len__(self):
        return self.len


class ExperienceReplayBuffer(_ReplayBuffer):
    def __init__(self, obs_dim: int, act_dim: int, size: int, seed: int = 0,
                 desired_goal_dim: int = 2) -> None:
        super().__init__(Experience.create_example(obs_dim, act_dim, desired_goal_dim),
                         size, seed)

    @classmethod
    def _from_leaves(cls, leaves, size):
        return cls(obs_dim=leaves[0].shape[-1], act_dim=leaves[1].shape[-1], size=size,
                   desired_goal_dim=leaves[5].shape[-1])


class HighLevelReplayBuffer(_ReplayBuffer):
    def __init__(self, obs_dim: int, subgoal_dim: int, low_action_dim: int, freq: int,
                 size: int, seed: int = 0, high_obs_dim: Optional[int] = None) -> None:
        super().__init__(HighLevelExperience.create_example(
            obs_dim=obs_dim, subgoal_dim=subgoal_dim, subgoal_update_frequency=freq,
            low_action_dim=low_action_dim,
            high_obs_dim=obs_dim + subgoal_dim if high_obs_dim is None else high_obs_dim,
        ), size, seed)

    @classmethod
    def _from_leaves(cls, leaves, size):
        return cls(obs_dim=leaves[5].shape[-1], subgoal_dim=leaves[1].shape[-1],
                   low_action_dim=leaves[6].shape[-1], freq=leaves[6].shape[1], size=size,
                   high_obs_dim=leaves[0].shape[-1])
