import jax
import json
import jax.numpy as jnp
import hashlib
import numpy as np
import optax
from gymnasium.envs.registration import register, registry


def accumulate_metrics(metrics):
    return {
        k: np.mean([metric[k] for metric in metrics])
        for k in metrics[0]
    }


def hash_config(cfg):
    config_str = json.dumps(cfg, sort_keys=True)
    return hashlib.md5(config_str.encode()).hexdigest()


def get_optimizer(lr0=2e-4, weight_decay=0.0, gradient_clip_val=1.0):
    optimizer = optax.adamw(lr0, weight_decay=weight_decay)
    if gradient_clip_val > 0.0:
        optimizer = optax.chain(
            optax.clip_by_global_norm(gradient_clip_val), optimizer)
    return optimizer


def delay_target_update(step, vars, target_vars, tau, update_every=1):
    return jax.lax.cond(
        step % update_every == 0,
        lambda target_params: optax.incremental_update(
            vars, target_params, tau),
        lambda target_params: target_params,
        target_vars
    )


def normal_log_prob(value, loc, scale):
    normalize_term = jnp.log(jnp.sqrt(2 * jnp.pi) * scale)
    value_scaled = (value - loc) / scale
    return -0.5 * value_scaled**2 - normalize_term


def register_pusht_envs() -> None:
    """Register ``PushTGoal-v0`` (``hrl/envs/pusht.py``)."""
    if "PushTGoal-v0" in registry:
        return
    register(
        id="PushTGoal-v0",
        entry_point="hrl.envs.pusht:PushTGoalEnv",
        max_episode_steps=300,
    )


def pusht_env_kwargs(cfg) -> dict:
    """The ``PushTGoalEnv`` arguments the train, eval and probe envs share.

    A run planning with a JEPA model (``algo.jepa_dynamics_path``) has every env
    observe that model's encoding of its frames; a pixel run (``algo.pixel_obs``)
    has every env observe the frame stack itself.
    """
    frameskip = int(cfg.pusht_frameskip)
    kwargs = dict(
        frameskip=frameskip,
        action_scale=float(cfg.pusht_action_scale),
        success_pos_px=float(cfg.pusht_success_pos_px),
        success_angle_deg=float(cfg.pusht_success_angle_deg),
        max_episode_steps=int(cfg.pusht_max_env_steps) // frameskip,
    )
    jepa_path = cfg.algo.get("jepa_dynamics_path")
    if jepa_path is not None:
        kwargs.update(jepa_path=str(jepa_path), jepa_step=cfg.algo.get("jepa_dynamics_step"))
    if cfg.algo.get("pixel_obs", False):
        kwargs.update(image_obs=True, image_size=int(cfg.algo.pixel_image_size),
                      frame_stack=int(cfg.algo.pixel_frame_stack))
    return kwargs
