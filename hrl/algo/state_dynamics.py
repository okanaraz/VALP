"""State-space dynamics ``x_{t+1} = f(x_t, u_t)`` of PushT's state features, pretrained
offline by ``scripts/pretrain_dynamics.py``. ``NormedLinear`` blocks (Dense -> LayerNorm
-> Mish) under a plain Dense head that predicts the standardized change of state.
"""

from typing import Any, Sequence, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from hrl.utils.misc import get_optimizer
from .latent_sac import NormedLinear
from .networks import mish

#: The model's ``normalizer`` collection: per-dimension vectors for the state (x),
#: the action (a) and the predicted change of state (d).
NORMALIZER_KEYS = ("x_mean", "x_std", "a_mean", "a_std", "d_mean", "d_std")


class StateDynamicsModel(nn.Module):
    """``x' = x + d_mean + d_std * MLP((x - x_mean) / x_std, (u - a_mean) / a_std)``.

    The six statistics sit in the ``normalizer`` collection, not trained.
    ``standardized_io`` makes the model take and return standardized states,
    ``(x - x_mean) / x_std``, with the same parameters.
    """

    state_dim: int
    hidden_dims: Sequence[int]
    # (sin, cos) column pairs rescaled to unit length after the step.
    angle_pairs: Sequence[Tuple[int, int]] = ()
    standardized_io: bool = False
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x, action, train: bool = False):
        def stat(name, dim, init):
            return self.variable("normalizer", name, init, (dim,), jnp.float32).value

        x_mean = stat("x_mean", self.state_dim, jnp.zeros)
        x_std = stat("x_std", self.state_dim, jnp.ones)
        a_mean = stat("a_mean", action.shape[-1], jnp.zeros)
        a_std = stat("a_std", action.shape[-1], jnp.ones)
        d_mean = stat("d_mean", self.state_dim, jnp.zeros)
        d_std = stat("d_std", self.state_dim, jnp.ones)

        if self.standardized_io:
            x = x * x_std + x_mean
        x_in = (x - x_mean) / x_std
        h = jnp.concatenate([x_in, (action - a_mean) / a_std], axis=-1)
        for dim in self.hidden_dims:
            h = NormedLinear(dim, activation=mish, dtype=self.dtype)(h, train=train)
        # Zero-initialized: an untrained model predicts the mean change.
        delta = nn.Dense(self.state_dim, kernel_init=nn.initializers.zeros,
                         dtype=self.dtype)(h)
        x_next = x + d_mean + d_std * delta
        for i, j in self.angle_pairs:
            norm = jnp.maximum(jnp.hypot(x_next[..., i], x_next[..., j]), 1e-6)
            x_next = x_next.at[..., i].divide(norm).at[..., j].divide(norm)
        if self.standardized_io:
            x_next = (x_next - x_mean) / x_std
        return x_next


@struct.dataclass
class DynamicsTrainState:
    # {"params": ..., "normalizer": ...}; only "params" is trained.
    variables: Any
    opt_state: optax.OptState


class StateDynamics:
    """Trains :class:`StateDynamicsModel` to predict the next state.

    Each batch is a set of windows: ``rollout_horizon + 1`` true states and the
    action chunks between them. The model is rolled forward from the first state on
    its own predictions, and step ``k``'s error is weighted by ``rollout_discount ** k``.
    """

    def __init__(
        self,
        obs_dim=None,
        act_dim=None,
        hidden_dims=(512, 512, 512, 512),
        lr=3e-4,
        weight_decay=0.0,
        gradient_clip_val=1.0,
        rollout_horizon=1,
        rollout_discount=0.9,
        angle_pairs=(),
        # Cosine decay of the learning rate to lr * lr_final_frac over this many
        # steps; None keeps it constant. Set it to the run's total_steps.
        lr_decay_steps=None,
        lr_final_frac=0.05,
    ):
        if obs_dim is None or act_dim is None:
            raise ValueError(
                "obs_dim and act_dim are set from the dataset by "
                "scripts/pretrain_dynamics.py; pass them when building the model elsewhere")
        if int(rollout_horizon) < 1:
            raise ValueError("rollout_horizon must be >= 1")
        if not 0.0 < float(rollout_discount) <= 1.0:
            raise ValueError("rollout_discount must lie in (0, 1]")
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.rollout_horizon = int(rollout_horizon)
        self.model = StateDynamicsModel(
            state_dim=self.obs_dim,
            hidden_dims=tuple(int(d) for d in hidden_dims),
            angle_pairs=tuple((int(i), int(j)) for i, j in (angle_pairs or ())),
        )
        if lr_decay_steps is not None:
            lr = optax.cosine_decay_schedule(float(lr), int(lr_decay_steps),
                                             alpha=float(lr_final_frac))
        self.optimizer = get_optimizer(
            lr, weight_decay=weight_decay, gradient_clip_val=gradient_clip_val)
        weights = float(rollout_discount) ** np.arange(self.rollout_horizon)
        self.step_weights = jnp.asarray(weights / weights.sum(), dtype=jnp.float32)

    def init_train_state(self, seed, normalizer) -> DynamicsTrainState:
        """Fresh parameters, with ``normalizer`` (see ``NORMALIZER_KEYS``) installed."""
        variables = self.model.init(
            jax.random.PRNGKey(seed),
            jnp.zeros((1, self.obs_dim)),
            jnp.zeros((1, self.act_dim)),
        )
        stats = {}
        for name in NORMALIZER_KEYS:
            value = jnp.asarray(normalizer[name], dtype=jnp.float32)
            expected = variables["normalizer"][name].shape
            if value.shape != expected:
                raise ValueError(f"normalizer[{name!r}] has shape {value.shape}, the model "
                                 f"expects {expected}")
            stats[name] = value
        variables = {"params": variables["params"], "normalizer": stats}
        return DynamicsTrainState(
            variables=variables, opt_state=self.optimizer.init(variables["params"]))

    def rollout(self, variables, x0, actions):
        """Roll ``actions`` ``[B, H, A]`` open-loop from ``x0`` ``[B, D]``; returns ``[B, H, D]``."""
        def step(x, u):
            x_next = self.model.apply(variables, x, u)
            return x_next, x_next

        _, traj = jax.lax.scan(step, x0, jnp.swapaxes(actions, 0, 1))
        return jnp.swapaxes(traj, 0, 1)

    def rollout_loss(self, pred, target, d_std):
        """Weighted mean squared error of a rollout, each dimension in units of its
        one-step change (``d_std``), and its per-step values ``[H]``."""
        err = pred - target
        per_step = jnp.mean(jnp.square(err / d_std), axis=(0, 2))
        return jnp.sum(self.step_weights * per_step), per_step

    def update(self, state: DynamicsTrainState, states, actions):
        """One gradient step on windows: ``states`` ``[B, H+1, D]``, ``actions`` ``[B, H, A]``."""
        normalizer = state.variables["normalizer"]

        def loss_fn(params):
            pred = self.rollout({"params": params, "normalizer": normalizer},
                                states[:, 0], actions)
            return self.rollout_loss(pred, states[:, 1:], normalizer["d_std"])

        params = state.variables["params"]
        (loss, per_step), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, opt_state = self.optimizer.update(grads, state.opt_state, params)
        params = optax.apply_updates(params, updates)
        info = {"loss": loss, "grad_norm": optax.global_norm(grads)}
        info.update({f"loss_step{k + 1}": per_step[k] for k in range(self.rollout_horizon)})
        new_state = state.replace(variables={**state.variables, "params": params},
                                  opt_state=opt_state)
        return new_state, info
