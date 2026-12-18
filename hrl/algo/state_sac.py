"""VALP-WM's high level from state: ``SAC_LATENT`` with a fixed standardizer as the
encoder and a pretrained state-space dynamics model, frozen, as the dynamics."""

import logging
import os.path as op
from typing import Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import yaml
from flax.serialization import from_state_dict

from hrl.utils import pusht_dataset
from .latent_sac import SAC_LATENT
from .checkpoints import assert_matching_shapes, open_source_checkpoints
from .state_dynamics import StateDynamicsModel

logger = logging.getLogger(__name__)


class StateStandardizer(nn.Module):
    """``z = (x - x_mean) / x_std`` with the pretraining run's statistics."""

    state_dim: int
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x, train: bool = False):
        mean = self.variable("normalizer", "x_mean", jnp.zeros,
                             (self.state_dim,), jnp.float32).value
        std = self.variable("normalizer", "x_std", jnp.ones,
                            (self.state_dim,), jnp.float32).value
        return (jnp.asarray(x, jnp.float32) - mean) / std


def read_dynamics_run(run_dir):
    """The ``dynamics`` and ``dataset`` sections of a pretraining run's config."""
    path = op.join(run_dir, "combined.yaml")
    if not op.isfile(path) or not op.isdir(op.join(run_dir, "checkpoints")):
        raise FileNotFoundError(
            f"{run_dir!r} has no combined.yaml and checkpoints/. state_dynamics_path is "
            "the run directory scripts/pretrain_dynamics.py wrote.")
    with open(path) as f:
        run_cfg = yaml.safe_load(f)
    return run_cfg["dynamics"], run_cfg["dataset"]


class SAC_STATE(SAC_LATENT):
    """:class:`SAC_LATENT` on states, planning with a pretrained dynamics model."""

    FROZEN_MODEL_KEYS: Tuple[str, ...] = ("encoder", "dynamics_model")

    def __init__(
        self,
        *args,
        dynamics_checkpoint_path=None,
        dynamics_checkpoint_step=None,
        # The env's frameskip and action scale, checked against the model's.
        expected_frameskip=None,
        expected_action_scale=None,
        **kwargs,
    ):
        if dynamics_checkpoint_path is None:
            raise ValueError("SAC_STATE needs dynamics_checkpoint_path, the pretraining run")
        self.dynamics_checkpoint_path = str(dynamics_checkpoint_path)
        self.dynamics_checkpoint_step = (
            None if dynamics_checkpoint_step is None else int(dynamics_checkpoint_step))
        dynamics_cfg, dataset_cfg = read_dynamics_run(self.dynamics_checkpoint_path)

        obs_dim = int(kwargs["obs_dim"])
        act_dim = int(kwargs["low_level_act_dim"])
        problems = []
        feature_version = dataset_cfg.get("feature_version")
        if feature_version != pusht_dataset.FEATURE_VERSION:
            problems.append(f"features {feature_version!r}, the env's are "
                            f"{pusht_dataset.FEATURE_VERSION!r}")
        if int(dynamics_cfg["obs_dim"]) != obs_dim:
            problems.append(f"state width {dynamics_cfg['obs_dim']}, the env's is {obs_dim}")
        if int(dynamics_cfg["act_dim"]) != act_dim:
            problems.append(f"action width {dynamics_cfg['act_dim']}, the env's is {act_dim}")
        if (expected_frameskip is not None
                and int(dataset_cfg["frameskip"]) != int(expected_frameskip)):
            problems.append(f"frameskip {dataset_cfg['frameskip']}, the env's is "
                            f"{expected_frameskip}")
        if (expected_action_scale is not None
                and float(dataset_cfg.get("action_scale", 1.0)) != float(expected_action_scale)):
            problems.append(f"action_scale {dataset_cfg.get('action_scale', 1.0)}, the env's "
                            f"is {expected_action_scale}")
        if problems:
            raise ValueError(
                f"the dynamics pretrained in {self.dynamics_checkpoint_path!r} does not fit "
                "this run: it was trained with " + "; ".join(problems) + ".")

        # The latent is the standardized state itself.
        kwargs["latent_dim"] = obs_dim
        super().__init__(*args, **kwargs)
        self.encoder = StateStandardizer(state_dim=obs_dim)
        self.dynamics_model = StateDynamicsModel(
            state_dim=obs_dim,
            hidden_dims=tuple(int(d) for d in dynamics_cfg["hidden_dims"]),
            angle_pairs=tuple((int(i), int(j)) for i, j in (dynamics_cfg.get("angle_pairs") or ())),
            standardized_io=True,
        )

    def init_train_state(self, cfg):
        state = super().init_train_state(cfg)
        dynamics = self.load_dynamics(state.variables["dynamics_model"])
        normalizer = dynamics["normalizer"]
        encoder = {"normalizer": {"x_mean": normalizer["x_mean"], "x_std": normalizer["x_std"]}}
        # Both are frozen, so their planning copies are the weights themselves.
        variables = {**state.variables, "encoder": encoder, "dynamics_model": dynamics}
        ema_variables = {**state.ema_variables, "encoder": encoder, "dynamics_model": dynamics}
        return state.replace(variables=variables, ema_variables=ema_variables)

    def load_dynamics(self, template):
        """The pretrained model's ``{"params", "normalizer"}``, checked against ``template``."""
        manager = open_source_checkpoints(self.dynamics_checkpoint_path)
        step = self.dynamics_checkpoint_step
        if step is None:
            step = manager.latest_step()
        if step is None or step not in manager.all_steps():
            raise FileNotFoundError(
                f"no checkpoint at step {step} in {self.dynamics_checkpoint_path!r}; "
                f"available: {sorted(manager.all_steps())}")
        restored = manager.restore(step)
        source = f"{self.dynamics_checkpoint_path} step {step}"
        loaded = from_state_dict(template, restored["variables"])
        assert_matching_shapes(template, loaded, source)
        logger.info("%s: dynamics loaded from %s and frozen", type(self).__name__, source)
        return jax.tree_util.tree_map(jnp.asarray, loaded)
