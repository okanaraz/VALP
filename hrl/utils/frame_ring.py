"""One shared ring of frames, and the pixel replay buffers on top of it.

:class:`PixelReplayBuffer` holds pixel VALP's transitions and
:class:`PixelHighLevelReplayBuffer` its segments. Every frame is stored once, in
:class:`FrameRing`, and a stack is rebuilt when it is sampled by following each
frame's link to the frame before it in the same episode; a segment is the ids of its
first and last frames.

Ids are global: frame ``g`` lives in slot ``g % capacity`` until ``capacity`` more
frames have been written. Sampling draws uniformly over the stored entries whose
frames are all still in the ring.

Before a step is stored, :meth:`FrameRing.sync` checks that the stack it would
rebuild for each env's newest frame is the observation the env shows, and if not
(the first step, or after a reset) writes that observation in as the start of a new
chain. After that each step writes one frame, the newest of ``next_obs``, so this
needs ``pusht_frameskip`` 1.
"""

from typing import NamedTuple, Tuple

import numpy as np

from .buffer import Experience


class PixelHighLevelExperience(NamedTuple):
    """A high-level segment with pixel observations, the task goal in its own field."""

    start_obs: np.ndarray       # [B, obs_dim] uint8
    start_goal: np.ndarray      # [B, subgoal_dim]: the high level's displacement
    reward: np.ndarray          # [B]: the segment's summed extrinsic reward
    done: np.ndarray            # [B]: terminated at the segment's last step
    final_obs: np.ndarray       # [B, obs_dim] uint8
    desired_goal: np.ndarray    # [B, goal_dim]: the task goal of the episode


def _sample_live(rng, n, size, live_fn, max_rounds=64):
    """``size`` uniform draws from the live entries among ``[0, n)``."""
    if n == 0:
        raise RuntimeError("sampling from an empty replay buffer")
    idx = rng.integers(0, n, size=size)
    dead = ~live_fn(idx)
    for _ in range(max_rounds):
        if not dead.any():
            return idx
        idx[dead] = rng.integers(0, n, size=int(dead.sum()))
        dead = ~live_fn(idx)
    if dead.any():
        pool = np.flatnonzero(live_fn(np.arange(n)))
        if pool.size == 0:
            raise RuntimeError("no live entries in the replay buffer: the frame ring "
                               "has overwritten every frame they read")
        idx[dead] = pool[rng.integers(0, pool.size, size=int(dead.sum()))]
    return idx


class FrameRing:
    """``capacity`` frames of ``(image_size, image_size, 3)`` and their episode links.

    Per slot: the frame, its global id, the id of the frame before it in its episode
    (its own id for an episode's first frame), and the oldest id its stack reads.
    """

    def __init__(self, capacity: int, image_size: int, frame_stack: int, n_envs: int):
        self.capacity = int(capacity)
        self.image_size = int(image_size)
        self.frame_stack = int(frame_stack)
        self.n_envs = int(n_envs)
        if min(self.capacity, self.image_size, self.frame_stack, self.n_envs) <= 0:
            raise ValueError("capacity, image_size, frame_stack and n_envs must be positive")
        s = self.image_size
        self.frames = np.empty((self.capacity, s, s, 3), dtype=np.uint8)
        self.gid = np.full(self.capacity, -1, dtype=np.int64)
        self.prev = np.zeros(self.capacity, dtype=np.int64)
        self.oldest = np.zeros(self.capacity, dtype=np.int64)
        self.written = 0
        # Each env's newest frame; -1 until the env is first synced.
        self.current = np.full(self.n_envs, -1, dtype=np.int64)

    @property
    def obs_dim(self) -> int:
        return self.image_size * self.image_size * 3 * self.frame_stack

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.frames, self.gid, self.prev, self.oldest))

    def __len__(self):
        return min(self.written, self.capacity)

    def live(self, oldest_ids: np.ndarray) -> np.ndarray:
        """Whether a sample whose oldest frame is ``oldest_ids`` is still in the ring."""
        oldest_ids = np.asarray(oldest_ids)
        return (oldest_ids >= 0) & (oldest_ids >= self.written - self.capacity)

    def _write(self, frames: np.ndarray, prev: np.ndarray) -> np.ndarray:
        """Write ``frames`` ``[N, S, S, 3]`` with links ``prev`` (-1: start); their ids."""
        n = frames.shape[0]
        if n > self.capacity:
            raise ValueError("cannot write more frames at once than the ring holds")
        ids = self.written + np.arange(n, dtype=np.int64)
        prev = np.where(prev < 0, ids, prev).astype(np.int64)
        slots = ids % self.capacity
        # The oldest frame the stack ending here reads.
        if self.frame_stack == 1:
            oldest = ids
        else:
            oldest = np.where(prev == ids, ids,
                              self._chain_oldest(prev, self.frame_stack - 2))
        self.frames[slots] = frames
        self.gid[slots] = ids
        self.prev[slots] = prev
        self.oldest[slots] = oldest
        self.written += n
        return ids

    def _chain_oldest(self, ids: np.ndarray, links: int) -> np.ndarray:
        """The id reached by following up to ``links`` links back from ``ids``."""
        ids = np.asarray(ids, dtype=np.int64).copy()
        for _ in range(links):
            ids = self.prev[ids % self.capacity]
        return ids

    def chain(self, ids: np.ndarray) -> np.ndarray:
        """``[..., frame_stack]`` ids of the stack ending at ``ids``, oldest first."""
        ids = np.asarray(ids, dtype=np.int64)
        out = np.empty(ids.shape + (self.frame_stack,), dtype=np.int64)
        out[..., -1] = ids
        for k in range(self.frame_stack - 2, -1, -1):
            out[..., k] = self.prev[out[..., k + 1] % self.capacity]
        return out

    def stack(self, ids: np.ndarray) -> np.ndarray:
        """The flat uint8 stacks ``[..., obs_dim]`` ending at frames ``ids``."""
        ids = np.asarray(ids, dtype=np.int64)
        slots = self.chain(ids) % self.capacity             # [..., F]
        frames = self.frames[slots]                          # [..., F, S, S, 3]
        frames = np.moveaxis(frames, -4, -2)                 # [..., S, S, F, 3]
        return frames.reshape(ids.shape + (self.obs_dim,))

    def sync(self, observation: np.ndarray) -> np.ndarray:
        """Make each env's newest frame the end of the stack it observes; their ids.

        ``observation`` is ``[n_envs, obs_dim]``. An env whose stack the ring already
        rebuilds is left alone; any other has its stack written in as a new chain.
        """
        observation = np.asarray(observation)
        if observation.shape != (self.n_envs, self.obs_dim):
            raise ValueError(f"expected observations [{self.n_envs}, {self.obs_dim}], "
                             f"got {observation.shape}")
        if observation.dtype != np.uint8:
            raise ValueError(f"expected uint8 observations, got {observation.dtype}")
        known = self.current >= 0
        slots = np.maximum(self.current, 0) % self.capacity
        known &= self.gid[slots] == self.current
        known &= self.live(np.where(known, self.oldest[slots], -1))
        if known.any():
            rebuilt = self.stack(self.current[known])
            same = np.all(rebuilt == observation[known], axis=-1)
            known[np.flatnonzero(known)[~same]] = False
        s, f = self.image_size, self.frame_stack
        for env in np.flatnonzero(~known):
            frames = observation[env].reshape(s, s, f, 3)
            frames = np.moveaxis(frames, -2, 0)               # [F, S, S, 3]
            # A leading run of equal frames is one start frame: its own link repeats it.
            first = 1
            while first < f and np.array_equal(frames[first], frames[0]):
                first += 1
            frames = np.concatenate([frames[:1], frames[first:]], axis=0)
            prev = -1
            for frame in frames:
                prev = int(self._write(frame[None], np.array([prev]))[0])
            self.current[env] = prev
        return self.current.copy()

    def advance(self, next_observation: np.ndarray) -> np.ndarray:
        """Write each env's newest frame of ``next_observation`` after its current one."""
        next_observation = np.asarray(next_observation)
        if next_observation.shape != (self.n_envs, self.obs_dim):
            raise ValueError(f"expected observations [{self.n_envs}, {self.obs_dim}], "
                             f"got {next_observation.shape}")
        if (self.current < 0).any():
            raise RuntimeError("advance before sync: the ring has no frame to link to")
        s = self.image_size
        newest = next_observation.reshape(self.n_envs, s, s, self.frame_stack, 3)[..., -1, :]
        ids = self._write(np.ascontiguousarray(newest), self.current)
        self.current = ids.copy()
        return ids


class PixelReplayBuffer:
    """Transitions on a :class:`FrameRing`: one per written frame.

    A frame written by :meth:`FrameRing.advance` is the ``next_obs`` of the step that
    produced it, so the transition's other fields live in the same slot; a frame
    written by :meth:`FrameRing.sync` starts a chain and is no transition's target.
    ``sample`` returns an :class:`~hrl.utils.buffer.Experience` with uint8 ``obs``/
    ``next_obs``.
    """

    def __init__(self, ring: FrameRing, act_dim: int, seed: int = 0):
        self.ring = ring
        cap = ring.capacity
        self.action = np.zeros((cap, int(act_dim)), dtype=np.float32)
        self.done = np.zeros(cap, dtype=np.bool_)
        # The oldest frame the transition's obs stack reads; -1 for a chain start.
        self.needs = np.full(cap, -1, dtype=np.int64)
        self.rng = np.random.default_rng(seed)

    @property
    def nbytes(self) -> int:
        own = sum(a.nbytes for a in (self.action, self.done, self.needs))
        return self.ring.nbytes + own

    def add_step(self, observation, action, terminated,
                 next_observation) -> Tuple[np.ndarray, np.ndarray]:
        """Store one vector step; the frame ids of ``observation`` and ``next_observation``.

        ``terminated`` is the stored ``done``: a time-limit truncation still bootstraps.
        """
        ring = self.ring
        before = ring.written
        obs_ids = ring.sync(observation)
        # Frames sync wrote are chain starts, no transition's target.
        self.needs[np.arange(before, ring.written) % ring.capacity] = -1
        next_ids = ring.advance(next_observation)
        slots = next_ids % ring.capacity
        n = len(next_ids)
        self.action[slots] = np.asarray(action, dtype=np.float32).reshape(n, -1)
        self.done[slots] = np.asarray(terminated, dtype=np.bool_)
        self.needs[slots] = ring.oldest[obs_ids % ring.capacity]
        return obs_ids, next_ids

    def _live(self, slots):
        # -1 marks a chain start, which `live` rejects along with overwritten reads.
        return self.ring.live(self.needs[slots])

    def __len__(self):
        return len(self.ring)

    def sample(self, size: int) -> Experience:
        ring = self.ring
        slots = _sample_live(self.rng, len(ring), size, self._live)
        next_ids = ring.gid[slots]
        obs_ids = ring.prev[slots]
        return Experience(
            obs=ring.stack(obs_ids),
            action=self.action[slots],
            done=self.done[slots],
            next_obs=ring.stack(next_ids),
        )

    def save(self, path) -> None:
        raise NotImplementedError("pixel replay buffers are not saved (save_buffers: False)")

    @classmethod
    def load(cls, path):
        raise FileNotFoundError("pixel replay buffers are not saved, so none can be loaded")


class PixelHighLevelReplayBuffer:
    """VALP's high-level buffer on the same :class:`FrameRing`: segments as frame ids."""

    def __init__(self, ring: FrameRing, size: int, subgoal_dim: int, goal_dim: int,
                 seed: int = 0):
        self.ring = ring
        self.max_len = int(size)
        self.start_id = np.full(self.max_len, -1, dtype=np.int64)
        self.final_id = np.full(self.max_len, -1, dtype=np.int64)
        # The oldest frame the segment reads: that of its start stack.
        self.needs = np.full(self.max_len, -1, dtype=np.int64)
        self.start_goal = np.zeros((self.max_len, int(subgoal_dim)), dtype=np.float32)
        self.reward = np.zeros(self.max_len, dtype=np.float32)
        self.done = np.zeros(self.max_len, dtype=np.bool_)
        self.desired_goal = np.zeros((self.max_len, int(goal_dim)), dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self.len = 0
        self.ptr = 0

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.start_id, self.final_id, self.needs,
                                      self.start_goal, self.reward, self.done,
                                      self.desired_goal))

    def __len__(self):
        return self.len

    def add_segments(self, start_ids, final_ids, start_goal, reward, done,
                     desired_goal) -> int:
        """Store segments from frame ``start_ids`` to ``final_ids``; how many were kept.

        A segment whose start frame is unknown (-1: its start was not stored, e.g. a
        run resumed mid-segment) or already overwritten is dropped.
        """
        start_ids = np.asarray(start_ids, dtype=np.int64)
        known = start_ids >= 0
        needs = np.where(known, self.ring.oldest[np.maximum(start_ids, 0) % self.ring.capacity],
                         -1)
        keep = known & self.ring.live(needs)
        # The slot must still hold the start frame itself, not a later one.
        keep &= self.ring.gid[np.maximum(start_ids, 0) % self.ring.capacity] == start_ids
        fields = (start_ids, np.asarray(final_ids, dtype=np.int64), needs,
                  np.asarray(start_goal, dtype=np.float32),
                  np.asarray(reward, dtype=np.float32), np.asarray(done, dtype=np.bool_),
                  np.asarray(desired_goal, dtype=np.float32))
        fields = tuple(f[keep] for f in fields)
        n = int(keep.sum())
        if n == 0:
            return 0
        slots = (self.ptr + np.arange(n)) % self.max_len
        for buf, value in zip((self.start_id, self.final_id, self.needs, self.start_goal,
                               self.reward, self.done, self.desired_goal), fields):
            buf[slots] = value
        self.ptr = (self.ptr + n) % self.max_len
        self.len = min(self.len + n, self.max_len)
        return n

    def _live(self, idx):
        return self.ring.live(self.needs[idx])

    def sample(self, size: int) -> PixelHighLevelExperience:
        idx = _sample_live(self.rng, self.len, size, self._live)
        return PixelHighLevelExperience(
            start_obs=self.ring.stack(self.start_id[idx]),
            start_goal=self.start_goal[idx],
            reward=self.reward[idx],
            done=self.done[idx],
            final_obs=self.ring.stack(self.final_id[idx]),
            desired_goal=self.desired_goal[idx],
        )

    def save(self, path) -> None:
        raise NotImplementedError("pixel replay buffers are not saved (save_buffers: False)")

    @classmethod
    def load(cls, path):
        raise FileNotFoundError("pixel replay buffers are not saved, so none can be loaded")


