"""Tests for the ant mazes (`hrl/envs/maze.py`): the registration table, the MDP
(needs ``mujoco_py``), the Gymnasium interface and the trainer's evaluation wiring.
"""

import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from pathlib import Path  # noqa: E402

from hrl.envs import maze, s_maze  # noqa: E402 -- gymnasium + numpy only

ENV_DIR = Path(maze.__file__).resolve().parent
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


@pytest.fixture(scope="module")
def gym_env():
    """``gymnasium`` with the maze ids registered, or a skip."""
    pytest.importorskip("mujoco_py")
    gym = pytest.importorskip("gymnasium")
    maze.register_maze_envs()
    return gym


# ---------------------------------------------------------------------------
# The registration table
# ---------------------------------------------------------------------------


def _reference_ids():
    """The base tasks' ids: 1000 steps for ``AntMaze`` (four rooms), 500 for the rest."""
    ids = {}
    for task in ("Maze", "Maze1", "Push", "Fall"):
        name = "Ant" + task
        horizon = 1000 if name == "AntMaze" else 500
        for test in ("", "Test"):
            ids[f"{name}{test}-v1"] = (name, test, bool(test), horizon)
    return ids


def test_registration_table_matches_the_reference():
    reference = _reference_ids()
    ours = set(dict(s_maze.s_maze_registrations()))
    assert ours == {"AntRUMaze-v1", "AntRUMazeTest-v1",
                    "AntRFourRooms-v1", "AntRFourRoomsTest-v1"}
    assert set(maze.MAZE_ENVS) - ours == set(reference)
    for env_id, (task, test, fix_goal, horizon) in reference.items():
        spec = maze.MAZE_ENVS[env_id]
        assert (spec["task"], spec["test"], spec["fix_goal"],
                spec["max_episode_steps"]) == (task, test, fix_goal, horizon), env_id


def test_the_default_task_is_registered():
    """The default task, ``AntMaze1-v1``, and its fixed-goal companion."""
    assert maze.is_maze_env("AntMaze1-v1")
    assert maze.fixed_goal_id("AntMaze1-v1") == "AntMaze1Test-v1"
    assert maze.MAZE_ENVS["AntMaze1-v1"]["max_episode_steps"] == 500
    # 1000 steps for the four-room maze.
    assert maze.MAZE_ENVS["AntMaze-v1"]["max_episode_steps"] == 1000


def test_other_ids_are_not_maze_ids():
    """The trainer refuses anything this says False to."""
    for env_id in ("AntMaze1-v0", "AntPush-v0", "AntFall-v0", "antmaze1-v1",
                   "AntMaze1Test", "AntNoSuchMaze-v1", "NoSuchEnv-v0", "", None):
        assert not maze.is_maze_env(env_id)


def test_fixed_goal_id_is_idempotent():
    """So a run launched on a ``...Test`` id scores that goal in both passes."""
    for env_id in ("AntMaze1Test-v1", "AntPushTest-v1"):
        assert maze.fixed_goal_id(env_id) == env_id


# ---------------------------------------------------------------------------
# The MDP
# ---------------------------------------------------------------------------

#: ``construct_maze``'s maps, transcribed, at the default scaling 4.
REFERENCE_MAPS = {
    "AntMaze1": ([[1, 1, 1, 1, 1],
                  [1, "r", 0, 0, 1],
                  [1, 1, 1, 0, 1],
                  [1, "g", 0, 0, 1],
                  [1, 1, 1, 1, 1]], 4),
    "AntPush": ([[1, 1, 1, 1, 1],
                 [1, 0, "r", 1, 1],
                 [1, 0, "Move.XY", 0, 1],
                 [1, 1, "g", 1, 1],
                 [1, 1, 1, 1, 1]], 4),
}


def _reference_fixed_goal(name):
    """Where ``GoalWrapper`` puts a ``Test`` env's goal, derived from the map.

    ``MazeEnv`` shifts every cell so the map's ``'r'`` is the world origin, so the goal
    is ``((col_g - col_r) * scaling, (row_g - row_r) * scaling)``.
    """
    structure, scaling = REFERENCE_MAPS[name]
    def find(marker):
        for i, row in enumerate(structure):
            for j, cell in enumerate(row):
                if cell == marker:
                    return i, j
        raise AssertionError(marker)
    row_r, col_r = find("r")
    row_g, col_g = find("g")
    return np.array([(col_g - col_r) * scaling, (row_g - row_r) * scaling], float)


@pytest.mark.parametrize("name", sorted(REFERENCE_MAPS))
def test_fixed_goal_is_the_maps_g(gym_env, name):
    env = gym_env.make(f"{name}Test-v1")
    try:
        obs, _ = env.reset(seed=0)
        expected = _reference_fixed_goal(name)
        np.testing.assert_allclose(obs["desired_goal"], expected)
        # And it does not move between episodes.
        obs2, _ = env.reset(seed=1)
        np.testing.assert_allclose(obs2["desired_goal"], expected)
    finally:
        env.close()


def test_reward_is_the_distance_and_nothing_else(gym_env):
    """``GoalWrapper``: ``reward = -distance * 0.1``, dense, unbonused, unnormalised.
    """
    env = gym_env.make("AntMaze1-v1")
    try:
        env.reset(seed=0)
        for _ in range(20):
            obs, reward, terminated, truncated, info = env.step(
                env.action_space.sample())
            distance = np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])
            assert reward == pytest.approx(-0.1 * distance)
            assert info["debug/min_goal_dist"] == pytest.approx(distance)
            assert info["debug/dense_reward"] == pytest.approx(-0.1 * distance)
            assert info["debug/any_success"] == float(distance < 1.5)
            assert info["debug/sparse_reward"] == -float(distance > 1.5)
            assert info["success"] is bool(distance < 1.5)
    finally:
        env.close()


def test_the_control_timestep_is_0_2_seconds():
    """``timestep="0.02"`` in ``ant.xml`` times ``frame_skip=10`` in ``ant.py``."""
    import re
    import xml.etree.ElementTree as ET

    xml_path = ENV_DIR / "assets" / "ant.xml"
    timestep = float(ET.parse(xml_path).find("option").get("timestep"))
    # It is positional: `mujoco_env.MujocoEnv.__init__(self, file_path, 10)`.
    frame_skip = int(re.search(r"MujocoEnv\.__init__\(self, file_path, (\d+)\)",
                               (ENV_DIR / "ant.py").read_text()).group(1))
    assert timestep == 0.02
    assert frame_skip == 10
    assert timestep * frame_skip == 0.2


def test_render_fps_is_the_control_rate(gym_env):
    """`metadata['render_fps']` is the control rate."""
    env = gym_env.make("AntMaze1-v1")
    try:
        assert env.unwrapped._maze_env.wrapped_env.dt == pytest.approx(0.2)
        assert env.metadata["render_fps"] == 5
    finally:
        env.close()


def test_success_radius_is_1_5(gym_env):
    """1.5, hardcoded in ``create_maze_env.py``."""
    env = gym_env.make("AntMaze1-v1")
    try:
        assert env.unwrapped.distance_threshold == 1.5
    finally:
        env.close()


def test_observation_is_29_dims(gym_env):
    """``qpos[:15] + qvel[:14]``, and the goal is its leading x/y (x/y/z on Fall)."""
    for env_id, goal_dim in (("AntMaze1-v1", 2), ("AntFall-v1", 3)):
        env = gym_env.make(env_id)
        try:
            obs, _ = env.reset(seed=0)
            assert obs["observation"].shape == (29,)
            assert obs["desired_goal"].shape == (goal_dim,)
            np.testing.assert_allclose(obs["achieved_goal"],
                                       obs["observation"][:goal_dim])
        finally:
            env.close()


def test_top_down_view_adds_the_grid_and_blanks_xy(gym_env):
    """``image_input``: 29 -> 104, x/y zeroed, the true position still scored."""
    env = gym_env.make("AntMaze1-v1", top_down_view=True)
    try:
        obs, _ = env.reset(seed=0)
        assert obs["observation"].shape == (29 + 5 * 5 * 3,)
        obs, reward, *_ = env.step(np.zeros(env.action_space.shape, np.float32))
        assert (obs["observation"][:2] == 0).all()
        # `achieved_goal` is taken before the mask, so the task is unchanged.
        assert np.linalg.norm(obs["achieved_goal"]) > 0
        assert reward == pytest.approx(
            -0.1 * np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
    finally:
        env.close()


@pytest.mark.parametrize("env_id,horizon", [("AntMaze1-v1", 500), ("AntMaze-v1", 1000)])
def test_timelimit_truncates_at_the_horizon(gym_env, env_id, horizon):
    """And nothing else ends the episode."""
    env = gym_env.make(env_id)
    try:
        env.reset(seed=0)
        zero = np.zeros(env.action_space.shape, np.float32)
        for step in range(1, horizon + 1):
            _, _, terminated, truncated, _ = env.step(zero)
            assert not terminated
            assert truncated == (step == horizon), step
    finally:
        env.close()


def test_success_does_not_end_the_episode(gym_env):
    """Standing on the goal is ``success`` but does not end the episode."""
    env = gym_env.make("AntMaze1-v1")
    try:
        obs, _ = env.reset(seed=0)
        maze_env = env.unwrapped._maze_env
        maze_env.wrapped_env.set_xy(np.asarray(obs["desired_goal"][:2]))
        obs, _, terminated, truncated, info = env.step(
            np.zeros(env.action_space.shape, np.float32))
        assert info["success"] is True, "the robot should be standing on the goal"
        assert terminated is False
        assert truncated is False
    finally:
        env.close()


# ---------------------------------------------------------------------------
# The interface
# ---------------------------------------------------------------------------


def test_action_rescaling_is_a_pure_reparameterisation(gym_env):
    """[-1, 1] reaches the simulator as the robot's [-16, 16]."""
    env = gym_env.make("AntMaze1-v1").unwrapped
    try:
        assert env.action_space.low.min() == -1.0
        assert env.action_space.high.max() == 1.0
        np.testing.assert_allclose(env._raw_high, 16.0)
        np.testing.assert_allclose(env._raw_low, -16.0)
        rng = np.random.RandomState(0)
        for _ in range(10):
            action = rng.uniform(-1, 1, size=8).astype(np.float32)
            np.testing.assert_allclose(env._to_env_action(action),
                                       16.0 * action.astype(np.float64), rtol=0, atol=1e-12)
    finally:
        env.close()


def test_the_seed_determines_the_goals_and_the_rollout(gym_env):

    def rollout(seed):
        env = gym_env.make("AntMaze1-v1")
        try:
            goals, positions = [], []
            for episode in range(3):
                obs, _ = env.reset(seed=seed if episode == 0 else None)
                goals.append(obs["desired_goal"].copy())
                for _ in range(5):
                    obs, *_ = env.step(np.full(8, 0.1, np.float32))
                positions.append(obs["achieved_goal"].copy())
            return np.array(goals), np.array(positions)
        finally:
            env.close()

    goals, positions = rollout(11)
    again_goals, again_positions = rollout(11)
    np.testing.assert_allclose(goals, again_goals)
    np.testing.assert_allclose(positions, again_positions)

    other_goals, _ = rollout(12)
    assert not np.allclose(goals, other_goals)

    # A drawn goal is inside the maze and not in a wall.
    env = gym_env.make("AntMaze1-v1")
    try:
        unwrapped = env.unwrapped
        for episode in range(20):
            obs, _ = env.reset(seed=episode)
            goal = obs["desired_goal"]
            assert (goal >= unwrapped.maze_low).all() and (goal <= unwrapped.maze_high).all()
            assert not unwrapped._maze_env.invalid_goal(goal[:2])
    finally:
        env.close()


def test_a_vector_env_gives_each_member_its_own_goal(gym_env):
    """Also a batched Dict observation, a masked reset and ``_elapsed_steps`` per member."""
    import types

    from gymnasium.vector.vector_env import AutoresetMode

    from hrl.utils.vec_env import elapsed_steps

    cfg = types.SimpleNamespace(image_input=False)
    env = maze.make_maze_vec(
        cfg, "AntMaze1-v1", num_envs=3, seed=0,
        vector_kwargs={"autoreset_mode": AutoresetMode.DISABLED})
    try:
        obs, _ = env.reset()
        assert obs["observation"].shape == (3, 29)
        goals = obs["desired_goal"]
        assert len({tuple(goal) for goal in goals}) == 3

        for _ in range(4):
            obs, reward, terminated, truncated, info = env.step(
                np.zeros(env.action_space.shape, np.float32))
        np.testing.assert_array_equal(elapsed_steps(env), [4, 4, 4])
        assert reward.shape == (3,)
        assert info["debug/min_goal_dist"].shape == (3,)

        env.reset(options={"reset_mask": np.array([True, False, True], np.bool_)})
        np.testing.assert_array_equal(elapsed_steps(env), [0, 4, 0])
    finally:
        env.close()


# ---------------------------------------------------------------------------
# The trainer wiring
# ---------------------------------------------------------------------------


def test_trainer_runs_two_eval_passes_on_a_maze_id():
    """A random-goal and a fixed-goal pass."""
    pytest.importorskip("jax")
    import types

    from hrl.trainer.off_policy import OffPolicyTrainer

    trainer = types.SimpleNamespace(
        cfg=types.SimpleNamespace(env_name="AntMaze1-v1", record_eval_videos=False),
        eval_env_random="random-env", eval_env_fixed="fixed-env", eval_env="random-env")
    passes = OffPolicyTrainer._eval_passes(trainer)
    assert [(p["name"], p["env"], p["suffix"], p["options"]) for p in passes] == [
        ("random", "random-env", "", None),
        ("fixed", "fixed-env", "_fixed", None),
    ]


def test_config_documents_the_env_defaults():
    """The env defaults of `configs/config.yaml`."""
    OmegaConf = pytest.importorskip("omegaconf").OmegaConf

    cfg = OmegaConf.load(CONFIG)
    assert cfg.env_name == "AntMaze1-v1"
    assert cfg.image_input is False
    assert cfg.maze_size_scaling is None
    assert cfg.horizon_scaling == "auto"


# ---------------------------------------------------------------------------
# maze_size_scaling
# ---------------------------------------------------------------------------


def test_maze_size_scaling_defaults_to_four():
    """`maze_env_kwargs` passes None through; None means 4."""
    import types

    cfg = types.SimpleNamespace(image_input=False)
    assert maze.maze_env_kwargs(cfg)["maze_size_scaling"] is None
    assert maze._MAZE_SIZE_SCALING == 4


def test_maze_size_scaling_is_read_from_the_config():
    """`maze_size_scaling` reaches the env, and None (the default 4) when it is absent."""
    import types

    cfg = types.SimpleNamespace(image_input=False, maze_size_scaling=2)
    assert maze.maze_env_kwargs(cfg)["maze_size_scaling"] == 2

    cfg = types.SimpleNamespace(image_input=False)
    assert maze.maze_env_kwargs(cfg)["maze_size_scaling"] is None


def test_maze_size_scaling_rescales_the_maze(gym_env):
    """The cell, the goal box and AntFall's goal height follow it; the radius does not."""
    default = gym_env.make("AntMaze-v1").unwrapped
    small = gym_env.make("AntMaze-v1", maze_size_scaling=2).unwrapped
    try:
        assert default.maze_size_scaling == 4
        assert small.maze_size_scaling == 2
        assert small.maze_structure == default.maze_structure
        np.testing.assert_allclose(small.maze_high * 2, default.maze_high)
        np.testing.assert_allclose(small.maze_low * 2, default.maze_low)
        assert small.distance_threshold == default.distance_threshold == 1.5
    finally:
        default.close()
        small.close()

    # AntFall's goal height is `scaling * 0.5 + 0.5`.
    fall = gym_env.make("AntFall-v1", maze_size_scaling=2).unwrapped
    try:
        assert fall.maze_size_scaling == 2
        assert fall.observation_space["desired_goal"].low[2] == pytest.approx(1.5)
    finally:
        fall.close()


# ---------------------------------------------------------------------------
# horizon_scaling
# ---------------------------------------------------------------------------


def _horizon_cfg(**overrides):
    """A config carrying the keys a horizon is computed from, plus `overrides`."""
    import types

    settings = dict(image_input=False)
    settings.update(overrides)
    return types.SimpleNamespace(**settings)


def test_horizon_follows_the_maze_by_default():
    """With `auto`, doubling the cell size doubles the episode."""
    assert maze.episode_horizon(
        _horizon_cfg(maze_size_scaling=8), "AntMaze-v1") == 2000
    assert maze.episode_horizon(
        _horizon_cfg(maze_size_scaling=8), "AntFall-v1") == 1000
    assert maze.episode_horizon(
        _horizon_cfg(maze_size_scaling=8), "AntPush-v1") == 1000
    assert maze.episode_horizon(
        _horizon_cfg(maze_size_scaling=8), "AntMazeTest-v1") == 2000
    assert maze.episode_horizon(
        _horizon_cfg(maze_size_scaling=2), "AntMaze-v1") == 500


def test_horizon_is_the_registered_one_at_scaling_four():
    """`auto` is a no-op at the default scaling 4."""
    for env_id, registered in (("AntMaze-v1", 1000), ("AntMaze1-v1", 500),
                               ("AntPush-v1", 500), ("AntFall-v1", 500)):
        assert maze.episode_horizon(_horizon_cfg(), env_id) == registered
        assert maze.episode_horizon(
            _horizon_cfg(maze_size_scaling=4), env_id) == registered


def test_horizon_follows_the_maze_on_every_task():
    cfg = _horizon_cfg(maze_size_scaling=8)
    assert maze.episode_horizon(cfg, "AntMaze1-v1") == 1000
    assert maze.episode_horizon(cfg, "AntPush-v1") == 1000
    assert maze.episode_horizon(cfg, "AntFall-v1") == 1000
    plain = _horizon_cfg()
    assert maze.episode_horizon(plain, "AntMaze1-v1") == 500
    assert maze.episode_horizon(plain, "AntPush-v1") == 500


def test_horizon_scaling_can_be_pinned_or_set_by_hand():
    """A number is that multiplier; 1 keeps the registered horizon."""
    assert maze.episode_horizon(
        _horizon_cfg(maze_size_scaling=8, horizon_scaling=1),
        "AntMaze-v1") == 1000
    assert maze.episode_horizon(
        _horizon_cfg(horizon_scaling=1.5), "AntMaze-v1") == 1500
    # Never zero.
    assert maze.episode_horizon(
        _horizon_cfg(horizon_scaling=0.0001), "AntMaze-v1") == 1
    for bad in (0, -1, "double"):
        with pytest.raises(ValueError):
            maze.episode_horizon(
                _horizon_cfg(horizon_scaling=bad), "AntMaze-v1")


def test_the_registration_table_carries_the_horizons():
    """The registered horizons are not scaled."""
    assert maze.MAZE_ENVS["AntMaze-v1"]["max_episode_steps"] == 1000
    assert maze.MAZE_ENVS["AntMaze1-v1"]["max_episode_steps"] == 500


def test_the_scaled_horizon_reaches_every_env_a_run_builds():
    """`make_maze_vec` passes the scaled horizon as `gym.make`'s `max_episode_steps`."""
    import hrl.envs.maze as module
    import hrl.utils.vec_env as vec_env

    cfg = _horizon_cfg(maze_size_scaling=8)
    seen = {}

    def fake_make_vec(_env_id, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop before building")

    original = vec_env.make_vec
    vec_env.make_vec = fake_make_vec
    try:
        with pytest.raises(RuntimeError):
            module.make_maze_vec(cfg, "AntMaze-v1", num_envs=1)
    finally:
        vec_env.make_vec = original

    assert seen["max_episode_steps"] == 2000
    assert "max_episode_steps" not in module.maze_env_kwargs(cfg)


def test_the_banner_flags_a_horizon_that_is_not_the_registered_one():
    """The banner shows the scaled horizon and the registered one."""
    scaled = maze._banner_horizon(
        _horizon_cfg(maze_size_scaling=8), "AntMaze-v1")
    assert scaled.startswith("2000 steps")
    assert "registered 1000" in scaled
    assert maze._banner_horizon(_horizon_cfg(), "AntMaze-v1") == "1000 steps"


def test_the_built_env_truncates_at_the_scaled_horizon(gym_env):
    """The built env's `TimeLimit` uses the scaled horizon."""
    cfg = _horizon_cfg(maze_size_scaling=8)
    env = maze.make_maze_vec(cfg, "AntMaze-v1", num_envs=1)
    try:
        member = env.envs[0]
        assert member.get_wrapper_attr("_max_episode_steps") == 2000
    finally:
        env.close()
    assert gym_env.spec("AntMaze-v1").max_episode_steps == 1000


# ---------------------------------------------------------------------------
# The goal marker
# ---------------------------------------------------------------------------



def test_goal_marker_is_a_sphere_at_the_success_radius(gym_env):
    """A sphere of the success radius at the goal."""
    from mujoco_py.generated import const

    env = gym_env.make("AntMaze1-v1", render_mode="rgb_array").unwrapped
    try:
        obs, _ = env.reset(seed=0)
        env.render()
        markers = env._render_viewer()._markers
        assert len(markers) == 1
        marker, = markers
        assert marker["type"] == const.GEOM_SPHERE
        np.testing.assert_allclose(marker["size"], 1.5)
        assert env.distance_threshold == 1.5
        # Centred on the goal in x/y, at half the wall height.
        np.testing.assert_allclose(marker["pos"][:2], obs["desired_goal"][:2])
        assert marker["pos"][2] == pytest.approx(
            env.maze_structure and env._maze_env.MAZE_HEIGHT / 2 * env.maze_size_scaling)
    finally:
        env.close()


def test_goal_marker_follows_the_goal_and_does_not_accumulate(gym_env):
    """One marker per frame, at the current goal."""
    env = gym_env.make("AntMaze1-v1", render_mode="rgb_array").unwrapped
    try:
        env.reset(seed=0)
        for _ in range(3):
            env.render()
        assert len(env._render_viewer()._markers) == 1

        obs, _ = env.reset(seed=1)
        env.render()
        markers = env._render_viewer()._markers
        assert len(markers) == 1
        np.testing.assert_allclose(markers[0]["pos"][:2], obs["desired_goal"][:2])
    finally:
        env.close()


def test_goal_marker_on_antfall_uses_the_goals_own_height(gym_env):
    """`Fall`'s goal is 3-D."""
    env = gym_env.make("AntFall-v1", render_mode="rgb_array").unwrapped
    try:
        obs, _ = env.reset(seed=0)
        env.render()
        marker, = env._render_viewer()._markers
        np.testing.assert_allclose(marker["pos"], obs["desired_goal"][:3])
    finally:
        env.close()



# ---------------------------------------------------------------------------
# Rendering with more than one env in the process
# ---------------------------------------------------------------------------


def test_a_members_frame_does_not_depend_on_the_other_members(gym_env):
    """An env's frame does not depend on which env rendered before it."""
    import types

    from hrl.envs.maze import make_maze_vec

    cfg = types.SimpleNamespace(image_input=False)
    env = make_maze_vec(cfg, "AntPushTest-v1", num_envs=4, seed=0,
                          render_mode="rgb_array")
    try:
        env.reset()
        member0 = env.envs[0].unwrapped
        env.render()

        # Up to one grey level of rasterisation noise.
        alone = member0.render().astype(int)
        assert np.abs(np.asarray(env.render()[0], int) - alone).max() <= 1

        env.envs[2].unwrapped.render()
        assert np.abs(member0.render().astype(int) - alone).max() <= 1
    finally:
        env.close()


def test_rendering_is_deterministic_for_a_fixed_state(gym_env):
    """Repeated renders of one state agree (up to one grey level)."""
    import types

    from hrl.envs.maze import make_maze_vec

    cfg = types.SimpleNamespace(image_input=False)
    env = make_maze_vec(cfg, "AntPushTest-v1", num_envs=3, seed=0,
                          render_mode="rgb_array")
    try:
        env.reset()
        shots = [np.asarray(env.render()[0]).astype(int) for _ in range(5)]
        for i, shot in enumerate(shots[1:], 1):
            assert np.abs(shot - shots[0]).max() <= 1, f"frame {i} differs by more"
    finally:
        env.close()


def test_closing_a_renderer_releases_the_token(gym_env):
    from hrl.envs import maze as lm

    env = gym_env.make("AntMaze1-v1", render_mode="rgb_array").unwrapped
    env.reset(seed=0)
    env.render()
    assert lm._last_render_owner is env
    env.close()
    assert lm._last_render_owner is None


# ---------------------------------------------------------------------------
# Video length
# ---------------------------------------------------------------------------


def test_eval_video_fps_default():
    OmegaConf = pytest.importorskip("omegaconf").OmegaConf

    cfg = OmegaConf.load(CONFIG)
    assert cfg.eval_video_fps == 50


def test_video_fps_prefers_the_config_over_the_envs_own_rate():
    """`eval_video_fps`, else the env's 5 Hz control rate."""
    pytest.importorskip("jax")
    import types

    from hrl.trainer.off_policy import OffPolicyTrainer

    fixed_rate_env = types.SimpleNamespace(metadata={"render_fps": 5})
    trainer = types.SimpleNamespace(cfg=types.SimpleNamespace(eval_video_fps=50),
                                    eval_env=fixed_rate_env)
    assert OffPolicyTrainer._video_fps(trainer) == 50

    # Null falls back to the env's own rate.
    trainer.cfg = types.SimpleNamespace(eval_video_fps=None)
    assert OffPolicyTrainer._video_fps(trainer) == 5


def test_maze_size_scaling_is_honoured_on_maze1_and_push(gym_env):
    """`Maze1` and `Push` follow `maze_size_scaling` too."""
    for env_id in ("AntMaze1-v1", "AntPush-v1"):
        env = gym_env.make(env_id, maze_size_scaling=2).unwrapped
        default = gym_env.make(env_id).unwrapped
        try:
            assert env.maze_size_scaling == 2
            assert default.maze_size_scaling == 4
            assert env.maze_structure == default.maze_structure
            np.testing.assert_allclose(env.maze_high * 2, default.maze_high)
            np.testing.assert_allclose(env.maze_low * 2, default.maze_low)
            assert env.distance_threshold == default.distance_threshold == 1.5
        finally:
            env.close()
            default.close()


def test_scaling_is_four_when_none_is_asked_for(gym_env):
    """A run that leaves `maze_size_scaling` unset is at scaling 4."""
    for scaling in (None, 4):
        env = gym_env.make("AntPush-v1", maze_size_scaling=scaling).unwrapped
        try:
            assert env.maze_size_scaling == 4
        finally:
            env.close()


def test_reward_type_is_read_from_the_config():
    """`reward_type` reaches the env, and dense when it is absent."""
    import types

    cfg = types.SimpleNamespace(image_input=False, reward_type="sparse")
    assert maze.maze_env_kwargs(cfg)["reward_type"] == "sparse"

    cfg = types.SimpleNamespace(image_input=False)
    assert maze.maze_env_kwargs(cfg)["reward_type"] == "dense"


def test_sparse_reward_is_the_goal_wrappers_branch(gym_env):
    """`-(distance > 1.5)` or `-0.1 * distance`, from `GoalWrapper.step`."""
    for reward_type, expected in (
        ("dense", lambda d, t: -0.1 * d),
        ("sparse", lambda d, t: -float(d > t)),
    ):
        env = maze.GoalMazeEnv(task="AntMaze1", reward_type=reward_type, seed=0)
        try:
            assert env._goal_env.reward_type == reward_type
            obs, _ = env.reset(seed=0)
            for _ in range(5):
                obs, reward, _, _, info = env.step(env.action_space.sample())
                distance = float(np.linalg.norm(
                    obs["achieved_goal"] - obs["desired_goal"]))
                assert reward == pytest.approx(
                    expected(distance, env.distance_threshold), abs=1e-6)
                assert info[f"debug/{reward_type}_reward"] == pytest.approx(
                    reward, abs=1e-6)
        finally:
            env.close()


def test_sparse_training_reward_leaves_the_success_test_alone(gym_env):
    """Success does not depend on the training reward."""
    envs = [maze.GoalMazeEnv(task="AntMaze1", reward_type=r, seed=0)
            for r in ("dense", "sparse")]
    try:
        for env in envs:
            env.reset(seed=0)
        for _ in range(10):
            action = envs[0].action_space.sample()
            steps = [env.step(action) for env in envs]
            assert steps[0][4]["is_success"] == steps[1][4]["is_success"]
            for key in ("debug/min_goal_dist", "debug/any_success",
                        "debug/dense_reward", "debug/sparse_reward"):
                assert steps[0][4][key] == pytest.approx(steps[1][4][key])
    finally:
        for env in envs:
            env.close()


def test_eval_envs_stay_dense_whatever_the_training_reward_is():
    """An explicit `reward_type` overrides the config's."""
    import types

    import hrl.envs.maze as module

    cfg = types.SimpleNamespace(image_input=False, reward_type="sparse",
                               n_eval_envs=1, eval_camera_distance=None)
    seen = {}

    def fake_make_vec(_env_id, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop before building")

    import hrl.utils.vec_env as vec_env
    original = vec_env.make_vec
    vec_env.make_vec = fake_make_vec
    try:
        with pytest.raises(RuntimeError):
            module.make_maze_vec(cfg, "AntMaze1-v1", num_envs=1,
                                   reward_type="dense", render_mode="rgb_array")
    finally:
        vec_env.make_vec = original

    assert seen["reward_type"] == "dense"
    assert module.maze_env_kwargs(cfg)["reward_type"] == "sparse"


def test_Maze_is_the_fourrooms_layout():
    """`AntMaze-v1` is the 11x11 four-room maze, `AntMaze1-v1` the 5x5 U-maze."""
    import importlib

    construct_maze = importlib.import_module(
        "hrl.envs.maze_env_utils").construct_maze

    four_rooms = construct_maze("Maze")
    assert (len(four_rooms), len(four_rooms[0])) == (11, 11)
    assert sum(row.count(1) for row in four_rooms[1:-1]) > 0
    assert sum(row.count("r") for row in four_rooms) == 1
    assert sum(row.count("g") for row in four_rooms) == 1
    assert maze.MAZE_ENVS["AntMaze-v1"]["task"] == "AntMaze"
    assert maze.MAZE_ENVS["AntMaze1-v1"]["task"] == "AntMaze1"
    assert len(construct_maze("Maze1")) == 5
