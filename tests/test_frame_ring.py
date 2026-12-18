"""The shared frame ring: every stack a buffer hands out is the one the env showed."""

import numpy as np
import pytest

from hrl.utils.frame_ring import FrameRing, PixelHighLevelReplayBuffer, PixelReplayBuffer

S, F = 4, 3


class FakeStackEnvs:
    """``n`` envs that keep a frame stack the way ``FrameStack`` does, on random frames."""

    def __init__(self, n, rng, max_len=7):
        self.n, self.rng, self.max_len = n, rng, max_len
        self.stacks = [None] * n
        self.t = np.zeros(n, int)
        for e in range(n):
            self._reset(e)

    def _frame(self):
        return self.rng.integers(0, 256, size=(S, S, 3), dtype=np.uint8)

    def _reset(self, e):
        self.stacks[e] = [self._frame()] * F
        self.t[e] = 0

    def obs(self):
        return np.stack([np.concatenate(s, axis=-1).reshape(-1) for s in self.stacks])

    def step(self):
        for e in range(self.n):
            self.stacks[e] = self.stacks[e][1:] + [self._frame()]
        self.t += 1
        done = (self.t >= self.max_len) | (self.rng.random(self.n) < 0.1)
        return self.obs(), done

    def reset(self, mask):
        for e in np.flatnonzero(mask):
            self._reset(e)
        return self.obs()


def run(capacity, steps, n=3, seed=0, high_size=1000, horizon=3):
    rng = np.random.default_rng(seed)
    ring = FrameRing(capacity, S, F, n)
    low = PixelReplayBuffer(ring, act_dim=2, seed=seed)
    high = PixelHighLevelReplayBuffer(ring, high_size, subgoal_dim=1, goal_dim=1, seed=seed)
    envs = FakeStackEnvs(n, rng)
    obs = envs.obs()
    reference = {}   # next frame id -> (obs, action, next_obs)
    high_ref = {}    # start frame id -> (start obs, final obs)
    seg_start = np.full(n, -1)
    seg_obs = [None] * n
    for step in range(steps):
        t = envs.t % horizon
        action = rng.normal(size=(n, 2)).astype(np.float32)
        next_obs, done = envs.step()
        obs_ids, next_ids = low.add_step(obs, action, done, next_obs)
        for e in range(n):
            reference[int(next_ids[e])] = (obs[e], action[e], next_obs[e])
            if t[e] == 0:
                seg_start[e], seg_obs[e] = obs_ids[e], obs[e]
        push = (t == horizon - 1) | done
        idx = np.flatnonzero(push)
        if idx.size:
            high.add_segments(seg_start[idx], next_ids[idx], np.zeros((idx.size, 1)),
                              np.zeros(idx.size), done[idx], np.zeros((idx.size, 1)))
            for e in idx:
                high_ref[int(seg_start[e])] = (seg_obs[e], next_obs[e])
        obs = envs.reset(done) if done.any() else next_obs
    return ring, low, high, reference, high_ref


@pytest.mark.parametrize("capacity", [10_000, 97])
def test_low_level_stacks_are_exact(capacity):
    ring, low, _, reference, _ = run(capacity, steps=400)
    for _ in range(20):
        batch = low.sample(64)
        assert batch.obs.dtype == np.uint8 and batch.obs.shape == (64, S * S * 3 * F)
        for obs, action, next_obs in zip(batch.obs, batch.action, batch.next_obs):
            matches = [r for r in reference.values()
                       if np.array_equal(r[2], next_obs) and np.array_equal(r[1], action)]
            assert len(matches) == 1
            np.testing.assert_array_equal(matches[0][0], obs)


def test_every_live_transition_rebuilds():
    ring, low, _, reference, _ = run(97, steps=400)
    slots = np.arange(len(ring))
    live = low._live(slots)
    assert live.sum() > 50
    for slot in slots[live]:
        next_id = int(ring.gid[slot])
        obs, action, next_obs = reference[next_id]
        np.testing.assert_array_equal(ring.stack(np.array([ring.prev[slot]]))[0], obs)
        np.testing.assert_array_equal(ring.stack(np.array([next_id]))[0], next_obs)
        np.testing.assert_array_equal(low.action[slot], action)


@pytest.mark.parametrize("capacity", [10_000, 97])
def test_high_level_segments_are_exact(capacity):
    ring, _, high, _, high_ref = run(capacity, steps=400)
    for _ in range(20):
        batch = high.sample(32)
        for start_obs, final_obs in zip(batch.start_obs, batch.final_obs):
            matches = [r for r in high_ref.values() if np.array_equal(r[0], start_obs)]
            assert any(np.array_equal(r[1], final_obs) for r in matches)


def test_reset_stack_is_one_frame_and_a_mid_episode_stack_is_three():
    ring = FrameRing(100, S, F, 1)
    a, b, c = (np.full((S, S, 3), v, np.uint8) for v in (1, 2, 3))
    ring.sync(np.concatenate([a, a, a], -1).reshape(1, -1))
    assert ring.written == 1
    ring.current[:] = -1
    stack = np.concatenate([a, b, c], -1).reshape(1, -1)
    ring.sync(stack)
    assert ring.written == 4
    np.testing.assert_array_equal(ring.stack(ring.current), stack)
    # Already in sync: nothing is written.
    ring.sync(stack)
    assert ring.written == 4


def test_sync_rewrites_after_an_unannounced_reset():
    ring = FrameRing(100, S, F, 1)
    low = PixelReplayBuffer(ring, act_dim=1)
    rng = np.random.default_rng(0)
    envs = FakeStackEnvs(1, rng)
    obs = envs.obs()
    next_obs, _ = envs.step()
    low.add_step(obs, np.zeros((1, 1)), np.zeros(1, bool), next_obs)
    obs = envs.reset(np.ones(1, bool))      # nobody tells the ring
    next_obs, _ = envs.step()
    obs_ids, _ = low.add_step(obs, np.zeros((1, 1)), np.zeros(1, bool), next_obs)
    np.testing.assert_array_equal(ring.stack(obs_ids), obs)
