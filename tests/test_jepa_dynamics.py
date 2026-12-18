"""The JEPA world model (hrl/algo/jepa_dynamics.py): shapes, the update, the
anti-collapse terms and diagnostics, and one short run of OfflineJEPATrainer."""

import os.path as op

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

from hrl.algo.jepa_dynamics import (
    ImageEncoder, JEPADynamics, LatentPredictor, LinearProbe, build_encoder, build_predictor,
    effective_rank, vicreg_terms)

SMALL = dict(latent_dim=16, encoder_channels=(8, 16), predictor_hidden_dims=(32, 32))


def frames(rng, shape):
    return jnp.asarray(rng.integers(0, 256, size=shape, dtype=np.uint8))


def normalizer(act_dim):
    return {"a_mean": np.zeros(act_dim, np.float32), "a_std": np.ones(act_dim, np.float32)}


@pytest.mark.parametrize("size, grid", [(64, 4), (96, 6)])
def test_encoder_shapes(size, grid):
    encoder = ImageEncoder(latent_dim=256)
    obs = jnp.zeros((2, size, size, 9), jnp.uint8)
    variables = encoder.init(jax.random.PRNGKey(0), obs)
    assert encoder.apply(variables, obs).shape == (2, 256)
    # Leading dimensions are kept: windows [B, T, S, S, C] -> [B, T, D].
    assert encoder.apply(variables, jnp.zeros((2, 3, size, size, 9), jnp.uint8)).shape == (
        2, 3, 256)
    kernel = variables["params"]["Dense_0"]["kernel"]
    assert kernel.shape == (grid * grid * 256, 256)


def test_predictor_starts_as_the_identity():
    predictor = LatentPredictor(latent_dim=8, hidden_dims=(16,))
    z = jnp.asarray(np.random.default_rng(0).normal(size=(5, 8)), jnp.float32)
    u = jnp.ones((5, 4))
    variables = predictor.init(jax.random.PRNGKey(0), z, u)
    assert set(variables["normalizer"]) == {"a_mean", "a_std"}
    np.testing.assert_array_equal(predictor.apply(variables, z, u), z)


def test_builders_ignore_extra_run_config_keys():
    """A run's whole ``dynamics`` section is passed to the builders, keys they do not
    read included."""
    run = dict(SMALL, _target_="hrl.algo.JEPADynamics", act_dim=2, state_weight=1.0,
               lr=3e-4, ema_decay=0.99)
    assert isinstance(build_predictor(**run), LatentPredictor)
    assert build_encoder(**run).latent_dim == 16


def test_init_train_state_layout():
    algo = JEPADynamics(act_dim=2, **SMALL)
    stats = {"a_mean": np.full(2, 0.5, np.float32), "a_std": np.full(2, 2.0, np.float32)}
    state = algo.init_train_state(0, (16, 16, 9), stats)
    assert set(state.variables) == {"encoder", "predictor"}
    assert set(state.variables["predictor"]) == {"params", "normalizer"}
    np.testing.assert_array_equal(state.variables["predictor"]["normalizer"]["a_std"], 2.0)
    for a, b in zip(jax.tree_util.tree_leaves(state.target_encoder),
                    jax.tree_util.tree_leaves(state.variables["encoder"])):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="normalizer"):
        algo.init_train_state(0, (16, 16, 9), normalizer(3))


def test_update_and_ema():
    rng = np.random.default_rng(0)
    algo = JEPADynamics(act_dim=2, rollout_horizon=3, ema_decay=0.9, **SMALL)
    state = algo.init_train_state(0, (16, 16, 9), normalizer(2))
    obs = frames(rng, (4, 4, 16, 16, 9))
    actions = jnp.asarray(rng.normal(size=(4, 3, 2)), jnp.float32)
    new_state, info = jax.jit(algo.update)(state, obs, actions)
    assert {"loss", "pred_loss", "pred_nmse", "var_loss", "cov_loss", "emb_std_mean", "emb_std_min",
            "grad_norm", "loss_step1", "loss_step2", "loss_step3"} <= set(info)
    assert all(np.isfinite(float(v)) for v in info.values())
    # target <- 0.9 target + 0.1 online, with the online weights after the step.
    for t_old, t_new, online in zip(
            jax.tree_util.tree_leaves(state.target_encoder),
            jax.tree_util.tree_leaves(new_state.target_encoder),
            jax.tree_util.tree_leaves(new_state.variables["encoder"])):
        np.testing.assert_allclose(t_new, 0.9 * t_old + 0.1 * online, rtol=1e-5, atol=1e-7)
    # The normalizer is not trained.
    np.testing.assert_array_equal(new_state.variables["predictor"]["normalizer"]["a_std"], 1.0)


def test_ema_decay_zero_tracks_the_online_encoder():
    rng = np.random.default_rng(1)
    algo = JEPADynamics(act_dim=2, rollout_horizon=2, ema_decay=0.0, **SMALL)
    state = algo.init_train_state(0, (16, 16, 6), normalizer(2))
    state, _ = algo.update(state, frames(rng, (4, 3, 16, 16, 6)),
                           jnp.zeros((4, 2, 2)))
    for a, b in zip(jax.tree_util.tree_leaves(state.target_encoder),
                    jax.tree_util.tree_leaves(state.variables["encoder"])):
        np.testing.assert_array_equal(a, b)


def test_rollout_shape_and_loss_weights():
    algo = JEPADynamics(act_dim=4, rollout_horizon=3, rollout_discount=0.5, **SMALL)
    state = algo.init_train_state(0, (16, 16, 3), normalizer(4))
    pred = algo.rollout(state.variables["predictor"], jnp.ones((2, 16)), jnp.zeros((2, 7, 4)))
    assert pred.shape == (2, 7, 16)
    np.testing.assert_allclose(algo.step_weights, np.array([1, 0.5, 0.25]) / 1.75)


def test_updates_fit_a_fixed_batch():
    rng = np.random.default_rng(2)
    algo = JEPADynamics(act_dim=2, rollout_horizon=2, lr=1e-3, **SMALL)
    state = algo.init_train_state(0, (16, 16, 6), normalizer(2))
    obs = frames(rng, (8, 3, 16, 16, 6))
    actions = jnp.asarray(rng.normal(size=(8, 2, 2)), jnp.float32)
    update = jax.jit(algo.update)
    losses = []
    for _ in range(60):
        state, info = update(state, obs, actions)
        losses.append(float(info["loss"]))
    assert losses[-1] < 0.5 * losses[0]


def test_vicreg_terms():
    rng = np.random.default_rng(0)
    var, cov, std = vicreg_terms(jnp.ones((256, 8)))
    assert float(var) == pytest.approx(1.0, abs=0.02) and float(cov) == pytest.approx(0.0)
    var, cov, std = vicreg_terms(jnp.asarray(rng.normal(size=(8192, 8)), jnp.float32))
    assert float(var) < 0.03 and float(cov) < 0.01
    assert std.shape == (8,)
    x = rng.normal(size=(8192, 1))
    var, cov, _ = vicreg_terms(jnp.asarray(np.repeat(x, 8, axis=1), jnp.float32))
    # Every off-diagonal covariance is ~1: 56 of them, over 8 dimensions.
    assert float(cov) == pytest.approx(7.0, rel=0.1)


def test_effective_rank():
    rng = np.random.default_rng(0)
    assert effective_rank(rng.normal(size=(4096, 16))) > 15.0
    low = rng.normal(size=(4096, 2)) @ rng.normal(size=(2, 16))
    assert effective_rank(low) < 2.01
    assert effective_rank(np.ones((100, 16))) == 0.0


def test_linear_probe_recovers_a_linear_map():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(2000, 12)) * rng.uniform(0.1, 5.0, 12)
    z[:, 3] = 7.0  # a dead dimension is harmless
    w, b = rng.normal(size=(12, 3)), rng.normal(size=3)
    y = z @ w + b
    probe = LinearProbe.fit(z, y, ridge=1e-8)
    np.testing.assert_allclose(probe(z), y, atol=1e-3)


@pytest.mark.parametrize("aux", [{}, {"state_weight": 1.0, "state_pred_weight": 1.0}])
def test_trainer_runs_saves_and_resumes(tmp_path, monkeypatch, aux):
    """A few steps of OfflineJEPATrainer on a written DINO-WM folder, then a resume;
    also with the auxiliary state losses, whose head is checkpointed."""
    from hrl.trainer.offline_jepa import OfflineJEPATrainer
    from hrl.utils import pusht_dataset
    from test_pusht_image_dataset import write_split

    monkeypatch.setattr(pusht_dataset, "_load_tensor", lambda path: np.load(path))
    data = tmp_path / "data"
    write_split(data / "train", [12, 10, 14])
    write_split(data / "val", [13, 11], first_episode=3)
    monkeypatch.chdir(tmp_path)
    dynamics = {"_target_": "hrl.algo.JEPADynamics", "act_dim": 2, "rollout_horizon": 2,
                **{k: list(v) if isinstance(v, tuple) else v for k, v in SMALL.items()}, **aux}
    cfg = OmegaConf.create({
        "seed": 0, "use_wandb": False, "batch_size": 4, "total_steps": 4,
        "log_every_n_step": 2, "eval_every_n_step": 2, "save_every_n_step": 2,
        "n_eval_windows": 8, "eval_horizons": [1, 3], "eval_batch_size": 4,
        "n_probe_train": 20, "n_probe_val": 10, "probe_ridge": 1e-3, "prefetch": 1,
        "resume_path": None, "resume_step": None, "dynamics": dynamics,
        "dataset": {
            "format": "dinowm_pusht_images", "name": "test", "path": str(data),
            "action_scale": 100.0, "frameskip": 1,
            "max_train_episodes": None, "image_size": 16,
            "frame_stack": 3, "cache_dir": str(tmp_path / "cache"), "decode_workers": 1,
            "in_memory": False},
    })
    algo = JEPADynamics(**{k: v for k, v in dynamics.items() if k != "_target_"})
    trainer = OfflineJEPATrainer(algo, cfg, verbose=0)
    assert trainer.obs_shape == (16, 16, 9)
    trainer.train()
    run_dir = trainer.output_dir
    assert run_dir.startswith(op.join("outputs", "test", "Jepadynamics"))
    with open(op.join(run_dir, "combined.yaml")) as f:
        assert yaml.safe_load(f)["dataset"]["frame_stack"] == 3
    ckpt = trainer.ckptr.restore(4)
    assert set(ckpt) == {"variables", "target_encoder", "opt_state"}
    assert set(ckpt["variables"]) == {"encoder", "predictor"} | (
        {"state_head"} if "state_weight" in aux else set())
    assert set(ckpt["variables"]["predictor"]) == {"params", "normalizer"}

    # The cache directory and decode settings are not part of the run's hash.
    other = OmegaConf.merge(cfg, {"dataset": {"cache_dir": str(tmp_path / "elsewhere"),
                                              "decode_workers": 3}})
    assert OfflineJEPATrainer(algo, other, verbose=0).get_model_identifier() == \
        trainer.get_model_identifier()

    resumed_cfg = OmegaConf.merge(cfg, {"total_steps": 6})
    resumed = OfflineJEPATrainer(algo, resumed_cfg, verbose=0)
    resumed.train(resume_path=run_dir)
    assert resumed.step == 6
    np.testing.assert_array_equal(
        jax.tree_util.tree_leaves(trainer.state.target_encoder)[0].shape,
        jax.tree_util.tree_leaves(resumed.state.target_encoder)[0].shape)
    assert sorted(resumed.ckptr.all_steps()) == [2, 4, 6]
