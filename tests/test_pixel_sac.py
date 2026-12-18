"""SAC_PIXEL's pieces: the encoder on flat stacks and the high-level split."""

import jax
import numpy as np
import pytest

from hrl.algo.pixel_sac import SAC_PIXEL, PixelEncoder
from hrl.utils.frame_ring import PixelHighLevelExperience

S, F = 16, 3
D = S * S * 3 * F


def test_encoder_reads_flat_stacks_batched_or_not():
    enc = PixelEncoder(image_size=S, frame_stack=F, latent_dim=16, channels=(8, 8))
    obs = np.random.default_rng(0).integers(0, 256, size=(4, D), dtype=np.uint8)
    params = enc.init(jax.random.PRNGKey(0), obs)
    z = enc.apply(params, obs)
    assert z.shape == (4, 16)
    # SimNorm: every group of 8 is a softmax.
    np.testing.assert_allclose(np.asarray(z).reshape(4, 2, 8).sum(-1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(enc.apply(params, obs[1]), z[1], rtol=1e-5, atol=1e-6)
    # uint8 and its float32 copy encode the same.
    np.testing.assert_allclose(enc.apply(params, obs.astype(np.float32)), z, rtol=1e-5,
                               atol=1e-6)


def test_split_reads_the_goal_field():
    algo = SAC_PIXEL.__new__(SAC_PIXEL)
    batch = PixelHighLevelExperience(
        start_obs=np.zeros((2, D), np.uint8), start_goal=np.zeros((2, 8), np.float32),
        reward=np.zeros(2, np.float32), done=np.zeros(2, bool),
        final_obs=np.ones((2, D), np.uint8), desired_goal=np.full((2, 4), 7, np.float32))
    start, final, goal = algo.split_high_level_obs(batch)
    assert start.dtype == np.uint8 and final.dtype == np.uint8
    np.testing.assert_array_equal(goal, batch.desired_goal)


def test_obs_width_is_checked():
    with pytest.raises(ValueError, match="wide"):
        SAC_PIXEL(obs_dim=D + 4, low_level_act_dim=2, subgoal_dim=8, latent_dim=16,
                  image_size=S, frame_stack=F, goal_dim=4)


def test_done_head_is_refused_from_pixels():
    from hrl.algo.valp import VALP
    with pytest.raises(ValueError, match="done_head"):
        VALP(obs_dim=D, act_dim=2, pixel_obs=True, pixel_image_size=S,
             pixel_frame_stack=F, done_head=True)
