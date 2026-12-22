"""VALP-WM's high level from pixels: ``SAC_LATENT`` on the latents of a pretrained JEPA
model, planning with its predictor, frozen.

``PushTGoalEnv(jepa_path=...)`` (``hrl/envs/jepa_observation.py``) already turns each
step's frames into the frozen target encoder's latent and appends the achieved goal,
which nothing reads; the encoder keeps the latent:

=============================  ==============================================
``encoder``                    :class:`LatentSlice`: the observation's first
                               ``latent_dim`` entries. Fixed.
``dynamics_model``             the run's predictor (``build_predictor``), frozen.
``goal_representation_model``  as in ``SAC_LATENT``, reading the latent.
``q_value_model``, ``critic``  Trained.
``actor``
=============================  ==============================================
"""

import logging
import os.path as op
from typing import Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import yaml
from flax.serialization import from_state_dict

from .jepa_dynamics import build_predictor
from .latent_sac import SAC_LATENT
from .checkpoints import assert_matching_shapes, open_source_checkpoints

logger = logging.getLogger(__name__)


class LatentSlice(nn.Module):
    """``obs[..., :latent_dim]``: the image latent, without the appended achieved goal."""

    latent_dim: int
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs, train: bool = False):
        return jnp.asarray(obs, jnp.float32)[..., :self.latent_dim]


def read_jepa_run(run_dir):
    """The ``dynamics`` and ``dataset`` sections of a JEPA pretraining run's config."""
    path = op.join(run_dir, "combined.yaml")
    if not op.isfile(path) or not op.isdir(op.join(run_dir, "checkpoints")):
        raise FileNotFoundError(
            f"{run_dir!r} has no combined.yaml and checkpoints/. jepa_dynamics_path is "
            "the run directory scripts/pretrain_dynamics.py --config-name pretrain_jepa "
            "wrote.")
    with open(path) as f:
        run_cfg = yaml.safe_load(f)
    return run_cfg["dynamics"], run_cfg["dataset"]


class SAC_JEPA(SAC_LATENT):
    """:class:`SAC_LATENT` on JEPA latents, planning with the pretrained predictor."""

    FROZEN_MODEL_KEYS: Tuple[str, ...] = ("encoder", "dynamics_model")

    def __init__(
        self,
        *args,
        jepa_checkpoint_path=None,
        jepa_checkpoint_step=None,
        # The env's frameskip and action scale, checked against the run's.
        expected_frameskip=None,
        expected_action_scale=None,
        **kwargs,
    ):
        if jepa_checkpoint_path is None:
            raise ValueError("SAC_JEPA needs jepa_checkpoint_path, the pretraining run")
        self.jepa_checkpoint_path = str(jepa_checkpoint_path)
        self.jepa_checkpoint_step = (
            None if jepa_checkpoint_step is None else int(jepa_checkpoint_step))
        dynamics_cfg, dataset_cfg = read_jepa_run(self.jepa_checkpoint_path)

        from hrl.envs.pusht import JEPA_GOAL_DIM

        obs_dim = int(kwargs["obs_dim"])
        act_dim = int(kwargs["low_level_act_dim"])
        latent_dim = int(dynamics_cfg["latent_dim"])
        problems = []
        if latent_dim + JEPA_GOAL_DIM != obs_dim:
            problems.append(f"latent width {latent_dim} (+{JEPA_GOAL_DIM} goal features), the "
                            f"env observes {obs_dim} (is the env built with jepa_path?)")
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
                f"the JEPA model pretrained in {self.jepa_checkpoint_path!r} does not fit "
                "this run: it was trained with " + "; ".join(problems) + ".")

        kwargs["latent_dim"] = latent_dim
        super().__init__(*args, **kwargs)
        self.encoder = LatentSlice(latent_dim=latent_dim)
        self.dynamics_model = build_predictor(**dynamics_cfg)

    def init_train_state(self, cfg):
        state = super().init_train_state(cfg)
        predictor = self.load_predictor(state.variables["dynamics_model"])
        # Both are frozen, so their planning copies are the weights themselves.
        variables = {**state.variables, "dynamics_model": predictor}
        ema_variables = {**state.ema_variables, "dynamics_model": predictor}
        return state.replace(variables=variables, ema_variables=ema_variables)

    def load_predictor(self, template):
        """The pretrained predictor's ``{"params", "normalizer"}``, checked against ``template``."""
        manager = open_source_checkpoints(self.jepa_checkpoint_path)
        step = self.jepa_checkpoint_step
        if step is None:
            step = manager.latest_step()
        if step is None or step not in manager.all_steps():
            raise FileNotFoundError(
                f"no checkpoint at step {step} in {self.jepa_checkpoint_path!r}; "
                f"available: {sorted(manager.all_steps())}")
        restored = manager.restore(step)
        source = f"{self.jepa_checkpoint_path} step {step}"
        loaded = from_state_dict(template, restored["variables"]["predictor"])
        assert_matching_shapes(template, loaded, source)
        logger.info("%s: predictor loaded from %s and frozen", type(self).__name__, source)
        return jax.tree_util.tree_map(jnp.asarray, loaded)
