"""The vector replay buffers: wrap-around, save/load and the done-oversampled batch."""

import numpy as np
import pytest

from hrl.utils.buffer import (
    Experience, ExperienceReplayBuffer, HighLevelExperience, HighLevelReplayBuffer)


def transitions(rng, n, obs_dim=3, act_dim=2):
    return Experience(obs=rng.normal(size=(n, obs_dim)).astype(np.float32),
                      action=rng.normal(size=(n, act_dim)).astype(np.float32),
                      done=rng.random(n) < 0.2,
                      next_obs=rng.normal(size=(n, obs_dim)).astype(np.float32))


def test_wraps_around_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    buf = ExperienceReplayBuffer(obs_dim=3, act_dim=2, size=10, seed=0)
    batches = [transitions(rng, 4) for _ in range(4)]
    for batch in batches:
        buf.add_batch(batch)
    assert len(buf) == 10 and buf.ptr == 6
    # Rows 10-15 overwrote slots 0-5.
    np.testing.assert_array_equal(buf.buffers[0][:2], batches[2].obs[2:])
    path = tmp_path / "low.pkl"
    buf.save(path)
    loaded = ExperienceReplayBuffer.load(path)
    assert (loaded.len, loaded.ptr, loaded.max_len) == (10, 6, 10)
    for a, b in zip(loaded.buffers, buf.buffers):
        np.testing.assert_array_equal(a, b)


def test_high_level_round_trips_a_partial_buffer(tmp_path):
    rng = np.random.default_rng(1)
    buf = HighLevelReplayBuffer(high_obs_dim=5, subgoal_dim=3, size=8, seed=0)
    batch = HighLevelExperience(start_obs=rng.normal(size=(3, 5)).astype(np.float32),
                                start_goal=rng.normal(size=(3, 3)).astype(np.float32),
                                reward=np.arange(3, dtype=np.float32),
                                done=np.array([False, True, False]),
                                final_obs=rng.normal(size=(3, 5)).astype(np.float32))
    buf.add_batch(batch)
    buf.save(tmp_path / "high.pkl")
    loaded = HighLevelReplayBuffer.load(tmp_path / "high.pkl")
    assert (loaded.len, loaded.max_len) == (3, 8)
    sample = loaded.sample(16)
    assert isinstance(sample, HighLevelExperience) and sample.start_obs.shape == (16, 5)
    with pytest.raises(ValueError, match="fields"):
        ExperienceReplayBuffer.load(tmp_path / "high.pkl")


def test_done_oversampled_batch():
    rng = np.random.default_rng(2)
    buf = ExperienceReplayBuffer(obs_dim=3, act_dim=2, size=100, seed=0)
    batch = transitions(rng, 100)
    batch = batch._replace(done=np.arange(100) == 7)
    buf.add_batch(batch)
    sample = buf.sample_done_oversampled(16, 0.25)
    assert sample.done[:4].all()
    np.testing.assert_array_equal(sample.obs[:4], np.repeat(batch.obs[7:8], 4, axis=0))
