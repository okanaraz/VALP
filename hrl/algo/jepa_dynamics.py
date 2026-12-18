"""A JEPA world model from images, pretrained offline: encoder + action-conditioned predictor.

The image counterpart of ``state_dynamics.py``, trained by
``scripts/pretrain_dynamics.py --config-name pretrain_jepa`` on DINO-WM's PushT
frames. There is no decoder and no pixel loss. An encoder maps a frame stack to
a latent ``z``, and a predictor steps it forward under the actions:
``z_{t+1} = g(z_t, u_t)``. Rolled out open-loop from the encoding of the first
frame, the predictions are pulled toward a target encoder's embeddings of the
frames that followed:

    loss = sum_k w_k |g^k(enc(o_t), u_t..) - sg(enc_ema(o_{t+k}))|^2 / D
           + var_weight * var(enc(o)) + cov_weight * cov(enc(o))

With ``state_weight`` > 0 a linear head on the online embeddings is also fit to
the true state features of every frame (standardized), weighted by it; with
``state_pred_weight`` > 0 the same head is applied to the predictor's rollout and
fit to the states that followed, so the predicted latents stay right in state
terms over the whole rollout, not only close to the target embeddings. The
offline data has the states; the encoder still reads only frames, at
pretraining and in RL. Off by default: the pure JEPA objective leaves the latent
free to drop what its own future does not need, and on PushT that is much of the
agent's and block's exact pose. The paper's JEPA model (``wm-jepa`` in
``experiments/paper.txt``) was trained with both at 1.

The target encoder is an exponential moving average of the online one
(``ema_decay``; 0 makes it a stop-gradient copy). The VICReg terms on the online
embeddings: ``var`` hinges each dimension's batch standard deviation at
``var_target`` and ``cov`` penalizes the off-diagonal covariance.

Checkpoint layout: ``variables/encoder``, ``variables/predictor`` (with the action
statistics in a ``normalizer`` collection), ``target_encoder`` (the env's frame
encoder in VALP-WM, ``hrl/envs/jepa_observation.py``) and, with ``state_weight`` > 0,
``variables/state_head``, which VALP does not use.
"""

import dataclasses
from typing import Any, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from hrl.utils.misc import get_optimizer
from .latent_sac import NormedLinear
from .networks import mish

#: The predictor's ``normalizer`` collection: the action chunk's statistics.
NORMALIZER_KEYS = ("a_mean", "a_std")


class ImageEncoder(nn.Module):
    """uint8 ``[..., S, S, C]`` frame stacks -> ``[..., latent_dim]``.

    Stride-2 4x4 convolutions, each followed by GroupNorm and Mish, then a linear
    map of the flattened grid.
    """

    latent_dim: int
    channels: Sequence[int] = (32, 64, 128, 256)
    groups: int = 8
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs, train: bool = False):
        lead = obs.shape[:-3]
        x = obs.reshape((-1,) + obs.shape[-3:]).astype(self.dtype) / 255.0 - 0.5
        for c in self.channels:
            x = nn.Conv(c, (4, 4), strides=(2, 2), padding="SAME", dtype=self.dtype)(x)
            x = nn.GroupNorm(num_groups=min(self.groups, c), dtype=self.dtype)(x)
            x = mish(x)
        z = nn.Dense(self.latent_dim, dtype=self.dtype)(x.reshape(x.shape[0], -1))
        return z.reshape(lead + (self.latent_dim,))


class LatentPredictor(nn.Module):
    """``z' = z + MLP(z, (u - a_mean) / a_std)``, with a zero-initialized output layer."""

    latent_dim: int
    hidden_dims: Sequence[int]
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, z, action, train: bool = False):
        def stat(name, init):
            return self.variable("normalizer", name, init, (action.shape[-1],),
                                 jnp.float32).value

        a_mean, a_std = stat("a_mean", jnp.zeros), stat("a_std", jnp.ones)
        h = jnp.concatenate([z, (action - a_mean) / a_std], axis=-1)
        for dim in self.hidden_dims:
            h = NormedLinear(dim, activation=mish, dtype=self.dtype)(h, train=train)
        delta = nn.Dense(self.latent_dim, kernel_init=nn.initializers.zeros,
                         dtype=self.dtype)(h)
        return z + delta


def build_encoder(latent_dim, encoder_channels=(32, 64, 128, 256), **_):
    """The :class:`ImageEncoder` a run's ``dynamics`` config describes (extra keys ignored)."""
    return ImageEncoder(latent_dim=int(latent_dim),
                        channels=tuple(int(c) for c in encoder_channels))


def build_predictor(latent_dim, predictor_hidden_dims=(1024,) * 6, **_):
    """The :class:`LatentPredictor` a run's ``dynamics`` config describes (extra keys
    ignored)."""
    return LatentPredictor(latent_dim=int(latent_dim),
                           hidden_dims=tuple(int(d) for d in predictor_hidden_dims))


def vicreg_terms(z, std_target=1.0, eps=1e-4):
    """VICReg's variance and covariance terms of embeddings ``z`` ``[N, D]``.

    ``var``: the mean over dimensions of ``relu(std_target - std_d)``; ``cov``: the
    sum of squared off-diagonal covariances over ``D``. Also returns the per-
    dimension standard deviations, for logging.
    """
    z = z - z.mean(0)
    std = jnp.sqrt(z.var(0) + eps)
    var = jnp.mean(jax.nn.relu(std_target - std))
    n, d = z.shape
    cov = z.T @ z / (n - 1)
    cov = (jnp.sum(jnp.square(cov)) - jnp.sum(jnp.square(jnp.diag(cov)))) / d
    return var, cov, std


def effective_rank(z) -> float:
    """RankMe of embeddings ``z`` ``[N, D]``: ``exp`` of the entropy of the normalized
    singular values of the centered embeddings (0 for a constant)."""
    z = np.asarray(z, dtype=np.float64)
    s = np.linalg.svd(z - z.mean(0), compute_uv=False)
    if s.sum() < 1e-12:
        return 0.0
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


@dataclasses.dataclass(frozen=True)
class LinearProbe:
    """A ridge regression from embeddings to targets, inputs standardized. NumPy."""

    z_mean: np.ndarray
    z_std: np.ndarray
    weight: np.ndarray
    bias: np.ndarray

    @classmethod
    def fit(cls, z, y, ridge=1e-3) -> "LinearProbe":
        """Fit to ``z`` ``[N, D]`` -> ``y`` ``[N, K]``; ``ridge`` is per sample, on
        standardized inputs. A constant input dimension gets weight 0."""
        z = np.asarray(z, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        z_mean, z_std = z.mean(0), z.std(0) + 1e-6
        x = (z - z_mean) / z_std
        y_mean = y.mean(0)
        gram = x.T @ x / len(x) + ridge * np.eye(x.shape[1])
        weight = np.linalg.solve(gram, x.T @ (y - y_mean) / len(x))
        return cls(z_mean, z_std, weight, y_mean)

    def __call__(self, z):
        x = (np.asarray(z, dtype=np.float64) - self.z_mean) / self.z_std
        return (x @ self.weight + self.bias).astype(np.float32)


@struct.dataclass
class JEPATrainState:
    # {"encoder": {"params"}, "predictor": {"params", "normalizer"}}; the params train.
    variables: Any
    # {"params"}: the EMA of variables["encoder"], never differentiated.
    target_encoder: Any
    opt_state: optax.OptState


class JEPADynamics:
    """Trains :class:`ImageEncoder` and :class:`LatentPredictor` JEPA-style.

    Each batch is a set of windows: ``rollout_horizon + 1`` frame stacks and the
    action chunks between them. The predictor rolls the first stack's online
    embedding forward on its own predictions, as the planner rolls it, and step
    ``k`` of that rollout is compared with the target encoder's embedding of
    stack ``k``, weighted by ``rollout_discount ** k``.
    """

    def __init__(
        self,
        act_dim=None,
        latent_dim=16,
        encoder_channels=(32, 64, 128, 256),
        predictor_hidden_dims=(1024,) * 6,
        lr=3e-4,
        weight_decay=0.0,
        gradient_clip_val=1.0,
        rollout_horizon=10,
        rollout_discount=0.9,
        ema_decay=0.99,
        var_weight=0.0,
        cov_weight=0.04,
        var_target=1.0,
        # Cosine decay of the learning rate to lr * lr_final_frac over this many
        # steps; None keeps it constant. Set it to the run's total_steps.
        lr_decay_steps=600_000,
        lr_final_frac=0.05,
        # Weight of the auxiliary loss fitting a linear head on the online
        # embeddings to the standardized state features; 0 leaves it out.
        state_weight=0.0,
        # Weight of the same readout on the predicted latents against the future
        # states; needs state_weight > 0 (the head it shares).
        state_pred_weight=0.0,
    ):
        if act_dim is None:
            raise ValueError(
                "act_dim is set from the dataset by scripts/pretrain_dynamics.py; pass it "
                "when building the model elsewhere")
        if int(rollout_horizon) < 1:
            raise ValueError("rollout_horizon must be >= 1")
        if not 0.0 < float(rollout_discount) <= 1.0:
            raise ValueError("rollout_discount must lie in (0, 1]")
        if not 0.0 <= float(ema_decay) < 1.0:
            raise ValueError("ema_decay must lie in [0, 1)")
        self.act_dim = int(act_dim)
        self.latent_dim = int(latent_dim)
        self.rollout_horizon = int(rollout_horizon)
        self.ema_decay = float(ema_decay)
        self.var_weight = float(var_weight)
        self.cov_weight = float(cov_weight)
        self.var_target = float(var_target)
        self.state_weight = float(state_weight)
        self.state_pred_weight = float(state_pred_weight)
        if self.state_pred_weight > 0 and self.state_weight <= 0:
            raise ValueError("state_pred_weight needs state_weight > 0, whose head it uses")
        self.encoder_channels = tuple(int(c) for c in encoder_channels)
        self.encoder = build_encoder(self.latent_dim, self.encoder_channels)
        self.predictor = build_predictor(self.latent_dim, predictor_hidden_dims)
        if lr_decay_steps is not None:
            lr = optax.cosine_decay_schedule(float(lr), int(lr_decay_steps),
                                             alpha=float(lr_final_frac))
        self.optimizer = get_optimizer(
            lr, weight_decay=weight_decay, gradient_clip_val=gradient_clip_val)
        weights = float(rollout_discount) ** np.arange(self.rollout_horizon)
        self.step_weights = jnp.asarray(weights / weights.sum(), dtype=jnp.float32)

    def init_train_state(self, seed, obs_shape, normalizer, state_stats=None) -> JEPATrainState:
        """Fresh weights for frame stacks of ``obs_shape`` ``(S, S, C)``, the
        predictor's ``normalizer`` (``NORMALIZER_KEYS``) installed. With
        ``state_weight`` > 0, ``state_stats`` (``f_mean``, ``f_std``: the state
        features' statistics) sets up the state head."""
        encoder_key, predictor_key, head_key = jax.random.split(jax.random.PRNGKey(seed), 3)
        encoder = self.encoder.init(encoder_key, jnp.zeros((1,) + tuple(obs_shape), jnp.uint8))
        predictor = self.predictor.init(
            predictor_key, jnp.zeros((1, self.latent_dim)), jnp.zeros((1, self.act_dim)))
        stats = {}
        for name in NORMALIZER_KEYS:
            value = jnp.asarray(normalizer[name], dtype=jnp.float32)
            expected = predictor["normalizer"][name].shape
            if value.shape != expected:
                raise ValueError(f"normalizer[{name!r}] has shape {value.shape}, the model "
                                 f"expects {expected}")
            stats[name] = value
        variables = {"encoder": {"params": encoder["params"]},
                     "predictor": {"params": predictor["params"], "normalizer": stats}}
        params = {"encoder": encoder["params"], "predictor": predictor["params"]}
        if self.state_weight > 0:
            if state_stats is None:
                raise ValueError("state_weight > 0 needs state_stats (f_mean, f_std)")
            stats = {k: jnp.asarray(state_stats[k], jnp.float32) for k in ("f_mean", "f_std")}
            head = nn.Dense(stats["f_mean"].shape[-1]).init(
                head_key, jnp.zeros((1, self.latent_dim)))
            variables["state_head"] = {"params": head["params"], "stats": stats}
            params["state_head"] = head["params"]
        return JEPATrainState(
            variables=variables,
            target_encoder={"params": encoder["params"]},
            opt_state=self.optimizer.init(params))

    def encode(self, encoder_variables, obs):
        return self.encoder.apply(encoder_variables, obs)

    def rollout(self, predictor_variables, z0, actions):
        """Roll ``actions`` ``[B, H, A]`` open-loop from ``z0`` ``[B, D]``; returns ``[B, H, D]``."""
        def step(z, u):
            z_next = self.predictor.apply(predictor_variables, z, u)
            return z_next, z_next

        _, traj = jax.lax.scan(step, z0, jnp.swapaxes(actions, 0, 1))
        return jnp.swapaxes(traj, 0, 1)

    def prediction_loss(self, pred, target):
        """Weighted mean squared error of a latent rollout, and its per-step values ``[H]``."""
        per_step = jnp.mean(jnp.square(pred - target), axis=(0, 2))
        return jnp.sum(self.step_weights * per_step), per_step

    def update(self, state: JEPATrainState, frames, actions, features=None):
        """One gradient step on windows: ``frames`` ``[B, H+1, S, S, C]``, ``actions``
        ``[B, H, A]``; ``features`` ``[B, H+1, F]``, the frames' states, for ``state_weight``."""
        normalizer = state.variables["predictor"]["normalizer"]
        target = jax.lax.stop_gradient(self.encode(state.target_encoder, frames[:, 1:]))
        use_state = self.state_weight > 0

        def loss_fn(params):
            z = self.encode({"params": params["encoder"]}, frames)
            pred = self.rollout({"params": params["predictor"], "normalizer": normalizer},
                                z[:, 0], actions)
            pred_loss, per_step = self.prediction_loss(pred, target)
            var, cov, std = vicreg_terms(z.reshape(-1, z.shape[-1]), self.var_target)
            loss = pred_loss + self.var_weight * var + self.cov_weight * cov
            aux = {}
            if use_state:
                stats = state.variables["state_head"]["stats"]
                head = nn.Dense(features.shape[-1])
                target_f = (features - stats["f_mean"]) / stats["f_std"]
                readout = head.apply({"params": params["state_head"]}, z)
                aux["state_loss"] = jnp.mean(jnp.square(readout - target_f))
                loss = loss + self.state_weight * aux["state_loss"]
                if self.state_pred_weight > 0:
                    pred_readout = head.apply({"params": params["state_head"]}, pred)
                    aux["state_pred_loss"] = jnp.mean(
                        jnp.square(pred_readout - target_f[:, 1:]))
                    loss = loss + self.state_pred_weight * aux["state_pred_loss"]
            return loss, (pred_loss, per_step, var, cov, std, aux)

        params = {"encoder": state.variables["encoder"]["params"],
                  "predictor": state.variables["predictor"]["params"]}
        if use_state:
            params["state_head"] = state.variables["state_head"]["params"]
        (loss, (pred_loss, per_step, var, cov, std, aux)), grads = \
            jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, opt_state = self.optimizer.update(grads, state.opt_state, params)
        params = optax.apply_updates(params, updates)
        target_encoder = jax.tree_util.tree_map(
            lambda t, o: self.ema_decay * t + (1.0 - self.ema_decay) * o,
            state.target_encoder, {"params": params["encoder"]})
        # Prediction error over the targets' variance (1: the batch mean).
        target_var = jnp.mean(jnp.var(target.reshape(-1, target.shape[-1]), axis=0))
        info = {
            "loss": loss,
            "pred_loss": pred_loss,
            "pred_nmse": jnp.mean(per_step) / target_var,
            "var_loss": var,
            "cov_loss": cov,
            "emb_std_mean": std.mean(),
            "emb_std_min": std.min(),
            "grad_norm": optax.global_norm(grads),
        }
        info.update(aux)
        info.update({f"loss_step{k + 1}": per_step[k] for k in range(self.rollout_horizon)})
        variables = {
            "encoder": {"params": params["encoder"]},
            "predictor": {"params": params["predictor"], "normalizer": normalizer},
        }
        if use_state:
            variables["state_head"] = {**state.variables["state_head"],
                                       "params": params["state_head"]}
        new_state = state.replace(variables=variables, target_encoder=target_encoder,
                                  opt_state=opt_state)
        return new_state, info
