"""VALP's replay buffers for vector observations: low-level transitions and high-level
segments. The pixel counterparts live in ``frame_ring.py``."""

import pickle
from typing import NamedTuple, Optional, Tuple, TypeVar

import jax.tree_util as tree
import numpy as np
from jax import ShapeDtypeStruct


def probe_batch_size(x: np.ndarray) -> Optional[int]:
    try:
        if x.ndim > 0:
            return x.shape[0]
        else:
            return None
    except AttributeError:
        return None


class Experience(NamedTuple):
    """A low-level transition: what VALP's latent dynamics and done head train on."""

    obs: np.ndarray
    action: np.ndarray
    done: np.ndarray
    next_obs: np.ndarray

    def batch_size(self) -> Optional[int]:
        return probe_batch_size(self.done)

    def __repr__(self):
        return f"Experience(size={self.batch_size()})"

    @staticmethod
    def create_example(obs_dim: int, action_dim: int, batch_size: Optional[int] = None):
        leading_dims = (batch_size,) if batch_size is not None else ()
        return Experience(
            obs=np.zeros((*leading_dims, obs_dim), dtype=np.float32),
            action=np.zeros((*leading_dims, action_dim), dtype=np.float32),
            done=np.zeros(leading_dims, dtype=np.bool_),
            next_obs=np.zeros((*leading_dims, obs_dim), dtype=np.float32),
        )


class HighLevelExperience(NamedTuple):
    """A high-level segment. ``start_obs``/``final_obs`` are the observation with the
    task goal concatenated on."""

    start_obs: np.ndarray
    start_goal: np.ndarray
    reward: np.ndarray
    done: np.ndarray
    final_obs: np.ndarray

    def batch_size(self) -> Optional[int]:
        return probe_batch_size(self.reward)

    def __repr__(self):
        return f"HighLevelExperience(size={self.batch_size()})"

    @staticmethod
    def create_example(high_obs_dim: int, subgoal_dim: int,
                       batch_size: Optional[int] = None):
        leading_dims = (batch_size,) if batch_size is not None else ()
        return HighLevelExperience(
            start_obs=np.zeros((*leading_dims, high_obs_dim), dtype=np.float32),
            start_goal=np.zeros((*leading_dims, subgoal_dim), dtype=np.float32),
            reward=np.zeros(leading_dims, dtype=np.float32),
            done=np.zeros(leading_dims, dtype=np.bool_),
            final_obs=np.zeros((*leading_dims, high_obs_dim), dtype=np.float32),
        )


T = TypeVar("T")


class ReplayBuffer:
    """A ring buffer of ``NamedTuple`` samples, one preallocated array per field."""

    #: The sample type; its ``create_example(**dims)`` gives the per-field shapes.
    sample_type = None

    def __init__(self, size: int, seed: int = 0, **dims) -> None:
        example = self.sample_type.create_example(**dims)
        spec = tree.tree_map(lambda x: ShapeDtypeStruct(x.shape, x.dtype), example)
        leaves, treedef = tree.tree_flatten(spec)
        self.buffers: Tuple[np.ndarray] = tuple(
            np.empty((size, *sd.shape), dtype=sd.dtype) for sd in leaves)
        self.treedef = treedef
        self.rng = np.random.default_rng(seed)
        self.max_len = size
        self.len = 0
        self.ptr = 0

    def add_batch(self, samples: T) -> None:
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

        self._advance(batch_size)

    def sample(self, size: int) -> T:
        indices = self.rng.integers(0, self.len, size=size)
        return self.sample_with_fixed_indices(indices)

    def sample_with_fixed_indices(self, indices: np.ndarray) -> T:
        leaves = tuple(np.take(buf, indices, axis=0) for buf in self.buffers)
        return tree.tree_unflatten(self.treedef, leaves)

    def save(self, path) -> None:
        if self.len < self.max_len:
            # Only the filled part.
            leaves = tuple(buf[:self.len] for buf in self.buffers)
        else:
            leaves = self.buffers
        with open(path, "wb") as f:
            pickle.dump({
                "leaves": leaves,
                "len": int(self.len),
                "ptr": int(self.ptr),
                "max_len": int(self.max_len),
            }, f)

    @classmethod
    def _dims(cls, leaves) -> dict:
        """The constructor's widths for saved ``leaves``."""
        raise NotImplementedError

    @classmethod
    def load(cls, path: str):
        with open(path, "rb") as f:
            payload = pickle.load(f)
        leaves = tuple(payload["leaves"])
        if len(leaves) != len(cls.sample_type._fields):
            raise ValueError(
                f"{path} holds {len(leaves)} fields, a {cls.sample_type.__name__} has "
                f"{len(cls.sample_type._fields)}")
        saved_len = int(payload["len"])
        obj = cls(size=max(int(payload["max_len"]), saved_len, 1), seed=0,
                  **cls._dims(leaves))
        for i, (src, dst) in enumerate(zip(leaves, obj.buffers)):
            if src.shape[1:] != dst.shape[1:]:
                raise ValueError(f"replay leaf {i} shape mismatch when loading '{path}': "
                                 f"saved {src.shape}, expected {dst.shape}")
            dst[:saved_len] = src
        obj.len = saved_len
        obj.ptr = int(payload["ptr"]) % obj.max_len
        return obj

    def _advance(self, size: int = 1):
        self.len = min(self.len + size, self.max_len)
        self.ptr = (self.ptr + size) % self.max_len

    def __len__(self):
        return self.len

    def __repr__(self):
        return (f"{type(self).__name__}(size={self.max_len}, len={self.len}, ptr={self.ptr}, "
                f"treedef={self.treedef})")


class ExperienceReplayBuffer(ReplayBuffer):
    """Low-level transitions."""

    sample_type = Experience

    def __init__(self, obs_dim: int, act_dim: int, size: int, seed: int = 0) -> None:
        super().__init__(size, seed, obs_dim=obs_dim, action_dim=act_dim)

    @classmethod
    def _dims(cls, leaves) -> dict:
        return {"obs_dim": int(leaves[0].shape[-1]), "act_dim": int(leaves[1].shape[-1])}

    def sample_done_oversampled(self, size: int, done_frac: float) -> Experience:
        """A batch whose first ``round(done_frac * size)`` rows are terminal
        transitions (drawn with replacement), the rest uniform; all uniform while
        the buffer holds no terminal transition."""
        # NamedTuple leaves flatten in field order.
        done_buf = self.buffers[Experience._fields.index("done")]
        pos_idx = np.flatnonzero(done_buf[:self.len])
        n_pos = int(round(done_frac * size)) if pos_idx.size else 0
        indices = np.concatenate([
            self.rng.choice(pos_idx, size=n_pos, replace=True) if n_pos else
            np.zeros(0, dtype=np.int64),
            self.rng.integers(0, self.len, size=size - n_pos),
        ])
        return self.sample_with_fixed_indices(indices)


class HighLevelReplayBuffer(ReplayBuffer):
    """High-level segments."""

    sample_type = HighLevelExperience

    def __init__(self, high_obs_dim: int, subgoal_dim: int, size: int, seed: int = 0) -> None:
        super().__init__(size, seed, high_obs_dim=high_obs_dim, subgoal_dim=subgoal_dim)

    @classmethod
    def _dims(cls, leaves) -> dict:
        return {"high_obs_dim": int(leaves[0].shape[-1]),
                "subgoal_dim": int(leaves[1].shape[-1])}
