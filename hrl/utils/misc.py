import jax
import json
import jax.numpy as jnp
import hashlib
import numpy as np
import optax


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
