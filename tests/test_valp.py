"""`VALP`: the config, a warm-up / sample / update loop on a fake vector env, and
goal-representation transfer. Needs jax; skipped without it.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

jax = pytest.importorskip("jax")
pytest.importorskip("flax.linen")

from hrl.algo.latent_sac import SAC_LATENT  # noqa: E402
from hrl.algo.latent_sac_transfer import SAC_LATENT_TRANSFER  # noqa: E402
from hrl.algo.valp import VALP  # noqa: E402

OBS_DIM, ACT_DIM, N_ENVS, EP_LEN, HORIZON = 29, 8, 4, 40, 5
ACT_LOW, ACT_HIGH = -1.0, 1.0
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
FROZEN = ("encoder", "dynamics_model", "q_value_model", "goal_representation_model")
TRAINED = ("critic", "actor", "log_alpha")
SOURCE_STEP = 500_000


class _FakeSubEnv:
    def __init__(self):
        self._elapsed_steps = 0


class _FakeVecEnv:
    """Dict-obs, autoreset-disabled vector env; the position is entries 0 and 1."""

    def __init__(self, n_envs=N_ENVS, seed=0):
        self.n = self.num_envs = n_envs
        self.rng = np.random.default_rng(seed)
        self.envs = [_FakeSubEnv() for _ in range(n_envs)]
        self.action_space = SimpleNamespace(
            shape=(n_envs, ACT_DIM),
            low=np.full((n_envs, ACT_DIM), ACT_LOW, np.float32),
            high=np.full((n_envs, ACT_DIM), ACT_HIGH, np.float32))
        self._state = self.rng.normal(size=(n_envs, OBS_DIM)).astype(np.float32)
        self._goal = self.rng.normal(size=(n_envs, 2)).astype(np.float32)
        self._t = np.zeros(n_envs, np.int32)

    def _obs(self):
        state = self._state.copy()
        return {"observation": state, "achieved_goal": state[:, :2].copy(),
                "desired_goal": self._goal.copy()}

    def reset(self, options=None, seed=None):
        mask = np.ones(self.n, bool)
        if options and "reset_mask" in options:
            mask = np.asarray(options["reset_mask"], bool)
        fresh = self.rng.normal(size=(self.n, OBS_DIM)).astype(np.float32)
        self._state[mask] = fresh[mask]
        self._t[mask] = 0
        for env, do_reset in zip(self.envs, mask):
            if do_reset:
                env._elapsed_steps = 0
        return self._obs(), {}

    def step(self, action):
        action = np.asarray(action)
        assert action.shape == (self.n, ACT_DIM)
        assert np.all(np.abs(action) <= ACT_HIGH + 1e-4)
        self._state = (self._state + 0.05 * self.rng.normal(size=self._state.shape)
                       ).astype(np.float32)
        self._state[:, :2] += 0.05 * action[:, :2]
        self._t += 1
        for env in self.envs:
            env._elapsed_steps += 1
        reward = -0.1 * np.linalg.norm(self._state[:, :2] - self._goal, axis=-1)
        terminated = np.zeros(self.n, bool)
        truncated = self._t >= EP_LEN
        info = {"debug/any_success": np.zeros(self.n)}
        return self._obs(), reward.astype(np.float32), terminated, truncated, info


def _cfg():
    return SimpleNamespace(seed=0, n_train_envs=N_ENVS, n_eval_envs=2, batch_size=16,
                           warmup_steps=16 * N_ENVS)


def _algo(**over):
    kwargs = dict(obs_dim=OBS_DIM, act_dim=ACT_DIM, horizon=HORIZON, subgoal_dim=4,
                  goal_dim=2, hidden_dims=[32, 32], latent_dim=32, num_of_candidates=4,
                  low_buffer_size=4000, high_buffer_size=1000, mppi_population_size=8,
                  mppi_num_iterations=1, mppi_elite_size=2, mppi_init_var=0.25)
    kwargs.update(over)
    return VALP(**kwargs)


def _ready(**over):
    cfg = _cfg()
    algo = _algo(**over)
    env = _FakeVecEnv()
    algo.init_buffer(OBS_DIM, ACT_DIM, cfg)
    state = algo.init_train_state(cfg)
    obs, step, _ = algo.warmup(cfg, env)
    return algo, env, cfg, state, obs, step


def _leaves(tree):
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(tree)]


def _identical(a, b):
    la, lb = _leaves(a), _leaves(b)
    return len(la) == len(lb) and all(np.array_equal(x, y) for x, y in zip(la, lb))


def _moved(a, b):
    return not _identical(a, b)


def _loop(algo, env, cfg, state, obs, step, n=3, seed=11):
    update_fn = jax.jit(algo.update)
    key = jax.random.PRNGKey(seed)
    policy_aux, key_sets, metrics = {}, [], {}
    for _ in range(n):
        key, sample_key, update_key = jax.random.split(key, 3)
        obs, policy_aux, _ = algo.sample(cfg, env, algo.get_action, state, obs,
                                         sample_key, policy_aux)
        state, metrics = algo.update_logic(cfg, update_fn, state, update_key, step)
        key_sets.append(frozenset(metrics))
        step += cfg.n_train_envs
    return state, metrics, key_sets, policy_aux


def test_the_config_builds_the_papers_valp():
    hydra = pytest.importorskip("hydra")
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    with hydra.initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        cfg = hydra.compose(config_name="config")
    algo = instantiate(OmegaConf.merge(cfg.algo, {"obs_dim": OBS_DIM, "act_dim": ACT_DIM}))
    assert isinstance(algo, VALP) and type(algo.latent_high) is SAC_LATENT
    assert algo.horizon == 10 and algo.subgoal_dim == 30
    assert cfg.algo.transfer is False and cfg.algo.transfer_checkpoint_path is None


def test_class_defaults_are_the_config():
    """Constructor defaults equal `configs/algo/valp.yaml`."""
    import inspect
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(CONFIGS / "algo" / "valp.yaml")
    algo = VALP(obs_dim=OBS_DIM, act_dim=ACT_DIM)
    runtime = {"obs_dim", "act_dim"}  # filled in from the environment
    for cls, rename in ((VALP, {}),
                        (SAC_LATENT, {"high_level_reward_scale": "reward_scale"})):
        params = inspect.signature(cls.__init__).parameters
        for key, value in OmegaConf.to_container(cfg).items():
            name = rename.get(key, key)
            if key in runtime or name not in params or OmegaConf.is_interpolation(cfg, key):
                continue
            default = params[name].default
            if name == "hidden_dims" and default is None:
                default = algo.latent_high.hidden_dims
            assert default == value, f"{cls.__name__}.{name}: {default!r} != {value!r}"


def test_full_loop_runs_moves_parameters_and_keeps_its_metric_keys():
    algo, env, cfg, state, obs, step = _ready()
    before = jax.tree_util.tree_map(lambda x: x, state.variables)
    state, _, key_sets, policy_aux = _loop(algo, env, cfg, state, obs, step)
    assert len(set(key_sets)) == 1, "metric key set changed between iterations"
    for name in ("encoder", "dynamics_model", "goal_representation_model",
                 "q_value_model", "critic", "actor"):
        assert _moved(before[name], state.variables[name]), name
    assert policy_aux["subgoal"].shape == (N_ENVS, 4)
    assert np.all(np.abs(policy_aux["high_action"]) <= 1.0 + 1e-5)


def _write_source(run_dir, state):
    from flax.serialization import to_state_dict
    from hrl.trainer.off_policy import OffPolicyTrainer

    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    manager = OffPolicyTrainer.get_ckpt_manager(os.path.join(run_dir, "checkpoints"))
    manager.save(SOURCE_STEP, to_state_dict(state))
    manager.wait_until_finished()


@pytest.fixture(scope="module")
def source_run(tmp_path_factory):
    """A trained-for-a-few-steps VALP run, checkpointed as the trainer does."""
    pytest.importorskip("orbax.checkpoint")
    algo, env, cfg, state, obs, step = _ready()
    state, *_ = _loop(algo, env, cfg, state, obs, step)
    run_dir = str(tmp_path_factory.mktemp("valp_source"))
    _write_source(run_dir, state)
    return run_dir, state


def _transfer_ready(run_dir, **over):
    return _ready(transfer=True, transfer_checkpoint_path=run_dir,
                  transfer_checkpoint_step=SOURCE_STEP, **over)


def test_transfer_swaps_the_learner_and_threads_the_arguments(source_run):
    run_dir, _ = source_run
    algo = _algo(transfer=True, transfer_checkpoint_path=run_dir,
                 transfer_checkpoint_step=SOURCE_STEP)
    assert type(algo.latent_high) is SAC_LATENT_TRANSFER
    assert algo.latent_high.transfer_checkpoint_path == run_dir
    assert algo.latent_high.transfer_checkpoint_step == SOURCE_STEP
    assert set(algo.latent_high.FROZEN_KEYS) == set(FROZEN)


def test_transfer_loads_the_whole_source_state(source_run):
    run_dir, source_state = source_run
    _, _, _, state, *_ = _transfer_ready(run_dir)
    for name in FROZEN + TRAINED + ("value_scale",):
        assert _identical(state.variables[name], source_state.variables[name]), name
    # The planner's copies equal the frozen networks.
    for name in ("encoder", "dynamics_model", "goal_representation_model"):
        assert _identical(state.ema_variables[name], state.variables[name]), name


def test_transfer_trains_only_the_high_level(source_run):
    run_dir, _ = source_run
    algo, env, cfg, state, obs, step = _transfer_ready(run_dir)
    before = jax.tree_util.tree_map(lambda x: x, state)
    state, _, key_sets, _ = _loop(algo, env, cfg, state, obs, step)
    for name in FROZEN:
        assert _identical(before.variables[name], state.variables[name]), name
        assert _identical(before.opt_state[name], state.opt_state[name]), name
    for name in ("encoder", "dynamics_model", "goal_representation_model"):
        assert _identical(before.ema_variables[name], state.ema_variables[name]), name
    for name in ("critic", "actor"):
        assert _moved(before.variables[name], state.variables[name]), name
    assert len(set(key_sets)) == 1, "metric key set changed between iterations"


def test_transfer_refuses_a_source_with_other_network_shapes(source_run):
    run_dir, _ = source_run
    algo = _algo(transfer=True, transfer_checkpoint_path=run_dir,
                 transfer_checkpoint_step=SOURCE_STEP, latent_dim=16)
    with pytest.raises(ValueError):
        algo.init_train_state(_cfg())


def test_a_checkpoint_path_without_transfer_warns(caplog, source_run):
    run_dir, _ = source_run
    with caplog.at_level("WARNING"):
        algo = _algo(transfer_checkpoint_path=run_dir)
    assert type(algo.latent_high) is SAC_LATENT
    assert "transfer=False" in caplog.text
