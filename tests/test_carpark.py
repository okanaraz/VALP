"""The car-parking task: registration, the paper's config, the env and the trainer wiring."""

import inspect
import os
import types
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

gym = pytest.importorskip("gymnasium")
pytest.importorskip("cv2")

from hrl.envs import carpark  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def cfg():
    hydra = pytest.importorskip("hydra")
    with hydra.initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        return hydra.compose(config_name="config")


def test_the_car_id_is_registered():
    carpark.register_car_envs()
    carpark.register_car_envs()  # safe to repeat
    assert "CarParkFinalRaster-v0" in gym.registry


def test_the_default_config_is_the_paper_run(cfg):
    assert cfg.env_name == "CarParkFinalRaster-v0"
    assert cfg.algo._target_ == "hrl.algo.VALP"
    assert cfg.algo.horizon == 10 and cfg.algo.subgoal_dim == 5
    assert list(cfg.algo.mppi_init_var) == [1.0, 0.25]
    assert (cfg.xy_tolerance, cfg.angle_tolerance,
            cfg.velocity_tolerance, cfg.steering_tolerance) == (1, 0.25, 10, 10)
    assert cfg.total_steps == 5_000_000


def test_class_defaults_are_the_config(cfg):
    """Building the env or the algorithm without arguments gives the paper's run too."""
    pytest.importorskip("jax")
    from omegaconf import OmegaConf
    from hrl.algo.latent_sac import SAC_LATENT
    from hrl.algo.valp import VALP
    from hrl.envs.car_park_final import CarParkFinalEnv

    def defaults(cls):
        return {name: p.default for name, p in inspect.signature(cls.__init__).parameters.items()
                if p.default is not inspect.Parameter.empty}

    def same(a, b):
        return list(a) == list(b) if isinstance(a, (list, tuple)) else a == b

    env_defaults = defaults(CarParkFinalEnv)
    for key, value in carpark.car_env_kwargs(cfg).items():
        if key != "max_episode_steps":
            assert same(env_defaults[key], value), key

    algo = OmegaConf.to_container(cfg.algo, resolve=True)
    valp_defaults, sac_defaults = defaults(VALP), defaults(SAC_LATENT)
    for key, value in algo.items():
        if key in ("_target_", "obs_dim", "act_dim"):
            continue
        assert same(valp_defaults[key], value), key
        if key in sac_defaults:
            assert same(sac_defaults[key], value), key


def _make(cfg, **overrides):
    carpark.register_car_envs()
    kwargs = {**carpark.car_env_kwargs(cfg), "reward_type": "sparse", **overrides}
    return gym.make("CarParkFinalRaster-v0", **kwargs).unwrapped


def test_every_config_key_reaches_the_env_and_the_spaces_are_the_cars(cfg):
    env = _make(cfg)
    try:
        assert env.observation_space["observation"].shape == (6,)
        np.testing.assert_array_equal(env.action_space.low, [-3.0, -1.0])
        np.testing.assert_array_equal(env.action_space.high, [3.0, 1.0])
        assert env.xy_tolerance == cfg.xy_tolerance
        assert env.velocity_tolerance == cfg.velocity_tolerance
        assert env.metadata["render_fps"] == round(1 / cfg.dt)
    finally:
        env.close()


def test_evaluation_goals_come_from_the_far_end_of_the_corridor(cfg):
    env = _make(cfg)
    try:
        xmin, xmax, ymin, ymax = env._evaluation_goal_square()
        for seed in range(20):
            env.reset(seed=seed, options={"evaluate": True})
            assert xmin <= env.goal[0] <= xmax and ymin <= env.goal[1] <= ymax
            # A goal's target speed and steering are zero.
            assert env.goal[4] == 0.0 and env.goal[5] == 0.0
    finally:
        env.close()


def test_the_paper_tolerances_never_check_speed_or_steering(cfg):
    """At velocity/steering tolerance 10 a car on the goal pose has parked, at any speed
    and steering."""
    env = _make(cfg)
    try:
        env.reset(seed=0)
        goal = env.goal.copy()
        for v, delta in ((cfg.max_velocity, 1.0), (-cfg.max_velocity, -1.0)):
            achieved = goal.copy()
            achieved[4:] = v, delta
            assert env._is_success(achieved, goal)
    finally:
        env.close()


def test_sparse_reward_is_minus_one_until_parked_and_success_ends_the_episode(cfg):
    env = _make(cfg, xy_tolerance=100.0, angle_tolerance=10.0)
    try:
        env.reset(seed=0)
        _, reward, terminated, _, info = env.step(np.zeros(2, np.float32))
        assert info["success"] and terminated and reward == 0.0
        assert info["debug/sparse_reward"] == reward
    finally:
        env.close()
    env = _make(cfg)
    try:
        env.reset(seed=0)
        _, reward, terminated, _, info = env.step(np.zeros(2, np.float32))
        assert not info["success"] and not terminated and reward == -1.0
        assert info["debug/sparse_reward"] == reward
    finally:
        env.close()


def test_the_dense_env_logs_the_sparse_reward_too(cfg):
    """`debug/sparse_reward` is the sparse env's reward whatever env reports it."""
    env = _make(cfg, reward_type="dense")
    try:
        env.reset(seed=0)
        _, reward, _, _, info = env.step(np.zeros(2, np.float32))
        assert info["debug/sparse_reward"] == -1.0 and reward != -1.0
    finally:
        env.close()


def test_render_is_an_rgb_frame(cfg):
    env = _make(cfg)
    try:
        env.reset(seed=0)
        frame = env.render()
        assert frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[2] == 3
        assert frame.shape[1] == 480
    finally:
        env.close()


def test_elapsed_steps_follows_the_time_limit_and_a_partial_reset(cfg):
    from gymnasium.vector.vector_env import AutoresetMode
    from hrl.utils.vec_env import elapsed_steps

    carpark.register_car_envs()
    env = gym.make_vec("CarParkFinalRaster-v0", num_envs=3, vectorization_mode="sync",
                       vector_kwargs={"autoreset_mode": AutoresetMode.DISABLED},
                       **carpark.car_env_kwargs(cfg))
    try:
        env.reset(seed=0)
        for _ in range(3):
            env.step(np.zeros((3, 2), np.float32))
        assert elapsed_steps(env).tolist() == [3, 3, 3]
        env.reset(options={"reset_mask": np.array([True, False, True])})
        assert elapsed_steps(env).tolist() == [0, 3, 0]
    finally:
        env.close()


def test_episodes_end_at_max_episode_steps(cfg):
    carpark.register_car_envs()
    env = gym.make("CarParkFinalRaster-v0", **{**carpark.car_env_kwargs(cfg),
                                               "max_episode_steps": 5})
    try:
        env.reset(seed=0)
        truncated = [env.step(np.zeros(2, np.float32))[3] for _ in range(5)]
        assert truncated == [False] * 4 + [True]
    finally:
        env.close()


def test_the_logged_video_is_the_first_env_that_parked():
    pytest.importorskip("jax")
    from hrl.trainer.off_policy import OffPolicyTrainer

    # Three envs over four steps: env 1 parks at step 2, env 2 after it was done.
    success = [[0, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1]]
    debug_steps = [{"debug/any_success": np.array(row, float)} for row in success]
    dead_idx = np.array([5, 3, 2])
    assert OffPolicyTrainer._select_video_env(None, debug_steps, dead_idx) == (1, "success")
    assert OffPolicyTrainer._select_video_env(None, debug_steps[:2], dead_idx) == (0, "default")


def test_video_size_meets_the_cap_on_both_sides():
    pytest.importorskip("jax")
    from hrl.trainer.off_policy import OffPolicyTrainer

    frame = np.zeros((186, 480, 3), np.uint8)
    car = types.SimpleNamespace(cfg=types.SimpleNamespace(eval_video_max_size=320))
    assert OffPolicyTrainer._video_size(car, frame) == (320, 124)
    # Null keeps the full resolution.
    full = types.SimpleNamespace(cfg=types.SimpleNamespace(eval_video_max_size=None))
    assert OffPolicyTrainer._video_size(full, frame) == (480, 186)
