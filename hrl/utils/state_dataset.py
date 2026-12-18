"""Episodes of state features and actions, the data the offline dynamics trainer reads."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct


@dataclasses.dataclass(frozen=True)
class Episodes:
    """Episodes laid end to end, padding dropped.

    Row ``i`` of ``actions`` is the action applied at row ``i`` of ``features``;
    within an episode it produced row ``i + 1``. An episode's last row has no
    successor, so its action is never read.
    """

    features: np.ndarray  # [M, D] float32
    actions: np.ndarray   # [M, A] float32
    lengths: np.ndarray   # [N] int64, summing to M

    def _offsets(self):
        return np.cumsum(self.lengths) - self.lengths

    def window_starts(self, horizon: int, frameskip: int) -> np.ndarray:
        """Every flat index ``t`` whose window ``t, t+k, ..., t+horizon*k`` stays in one episode."""
        within = np.arange(len(self.features)) - np.repeat(self._offsets(), self.lengths)
        remaining = np.repeat(self.lengths, self.lengths) - within
        return np.flatnonzero(remaining > horizon * frameskip).astype(np.int32)

    def episode_start(self) -> np.ndarray:
        """``[M]``: the flat index of each row's episode's first row."""
        return np.repeat(self._offsets(), self.lengths)

    def select(self, episode_ids) -> "Episodes":
        """The episodes at ``episode_ids``, in that order."""
        episode_ids = np.asarray(episode_ids, dtype=np.int64)
        rows = episode_rows(self.lengths, episode_ids)
        return Episodes(self.features[rows], self.actions[rows], self.lengths[episode_ids])


def episode_rows(lengths, episode_ids) -> np.ndarray:
    """The flat rows of the episodes at ``episode_ids``, in that order, of episodes
    of ``lengths`` laid end to end."""
    lengths = np.asarray(lengths, dtype=np.int64)
    episode_ids = np.asarray(episode_ids, dtype=np.int64)
    offsets = np.cumsum(lengths) - lengths
    return np.concatenate([
        np.arange(start, start + n)
        for start, n in zip(offsets[episode_ids], lengths[episode_ids])
    ])


def normalizer_stats(episodes: Episodes, frameskip: int) -> dict:
    """Per-dimension statistics for ``StateDynamicsModel``'s ``normalizer``.

    ``x`` over every state; ``a`` over every action that has a successor, tiled
    ``frameskip`` times (one copy per action of a chunk); ``d`` over every
    ``frameskip``-step change of state, the quantity the model predicts.
    """
    x = episodes.features
    t = episodes.window_starts(1, frameskip)
    delta = x[t + frameskip] - x[t]
    actions = episodes.actions[episodes.window_starts(1, 1)]
    x_std = np.maximum(x.std(0), 1e-6)
    stats = {
        "x_mean": x.mean(0),
        "x_std": x_std,
        "a_mean": np.tile(actions.mean(0), frameskip),
        "a_std": np.tile(np.maximum(actions.std(0), 1e-6), frameskip),
        "d_mean": delta.mean(0),
        # Floored at 1e-3 of the state's spread.
        "d_std": np.maximum(delta.std(0), 1e-3 * x_std),
    }
    return {name: value.astype(np.float32) for name, value in stats.items()}


@struct.dataclass
class Windows:
    """Fixed-length windows over :class:`Episodes`, held on device.

    The window at flat index ``t`` is ``horizon + 1`` states ``x_t, x_{t+k}, ...,
    x_{t+horizon*k}`` and ``horizon`` action chunks, each the ``k = frameskip``
    actions between two of those states concatenated. Pass an instance into jitted
    code as an argument rather than closing over it.
    """

    features: jax.Array  # [M, D]
    actions: jax.Array   # [M, A]
    starts: jax.Array    # [W] int32
    horizon: int = struct.field(pytree_node=False)
    frameskip: int = struct.field(pytree_node=False)

    @classmethod
    def create(cls, episodes: Episodes, horizon: int, frameskip: int) -> "Windows":
        starts = episodes.window_starts(horizon, frameskip)
        if len(starts) == 0:
            raise ValueError(
                f"no episode is longer than horizon * frameskip = {horizon * frameskip} steps")
        return cls(jnp.asarray(episodes.features), jnp.asarray(episodes.actions),
                   jnp.asarray(starts), horizon, frameskip)

    def gather(self, starts):
        """States ``[B, H+1, D]`` and action chunks ``[B, H, k*A]`` of the windows at ``starts``."""
        states = self.features[starts[:, None] + self.frameskip * jnp.arange(self.horizon + 1)]
        actions = self.actions[starts[:, None] + jnp.arange(self.horizon * self.frameskip)]
        return states, actions.reshape(starts.shape[0], self.horizon, -1)

    def sample(self, key, batch_size: int):
        """``batch_size`` windows drawn uniformly, with replacement."""
        idx = jax.random.randint(key, (batch_size,), 0, self.starts.shape[0])
        return self.gather(self.starts[idx])
