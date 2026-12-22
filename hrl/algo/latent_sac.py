import jax
import jax.numpy as jnp
import optax
import flax.linen as nn
from typing import Callable, Sequence, Optional, Tuple
from .common import Algorithm, TrainState
from .networks import mish
from hrl.utils.misc import get_optimizer, delay_target_update, normal_log_prob

LOG_STD_MIN = -10.0
LOG_STD_MAX = 2.0

class SimNorm(nn.Module):
    dim: int = 8

    @nn.compact
    def __call__(self, x):
        if self.dim <= 0:
            return x
        last_dim = x.shape[-1]
        assert last_dim % self.dim == 0, "latent_dim must be divisible by simnorm_dim"
        x = x.reshape(*x.shape[:-1], last_dim // self.dim, self.dim)
        x = jax.nn.softmax(x, axis=-1)
        return x.reshape(*x.shape[:-2], last_dim)

class Encoder(nn.Module):
    hidden_dims: Sequence[int]
    latent_dim: int
    simnorm_dim: int
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs, train: bool = False):
        x = obs
        for dim in self.hidden_dims:
            x = NormedLinear(dim, activation=mish, dtype=self.dtype)(x, train=train)
        x = NormedLinear(self.latent_dim, activation=None, dtype=self.dtype)(x, train=train)
        return SimNorm(self.simnorm_dim)(x)


class DynamicsModel(nn.Module):
    latent_dim: int
    hidden_dims: Sequence[int]
    simnorm_dim: int = 0
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, z,action, train: bool = False):
        x = jnp.concatenate([z, action], axis=-1)
        for dim in self.hidden_dims:
            x = NormedLinear(dim, activation=mish, dtype=self.dtype)(x, train=train)
        x = NormedLinear(self.latent_dim, activation=None, dtype=self.dtype)(x, train=train)
        return SimNorm(self.simnorm_dim)(x)


class GoalRepresentationModel(nn.Module):
    """Goal representation ``f(z) = c * tanh((y - mu) / (sigma * c))``.

    ``y`` is a LayerNormed linear projection of an MLP of ``z``; ``mu`` and
    ``sigma`` are running per-dimension statistics of ``y`` in the ``batch_stats``
    collection, updated from each training batch when ``train`` is set and
    ``batch_stats`` is mutable (the first batch seeds them).
    """

    hidden_dims: Sequence[int]
    goal_representation_dim: int
    # Output bound ``c``.
    scale: float = 1.0
    # EMA rate of the running statistics.
    stats_momentum: float = 0.01
    # EMA rate of the running variance; None uses ``stats_momentum``.
    var_momentum: Optional[float] = None
    stats_eps: float = 1e-6
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, z, train: bool = False):
        x = z
        for dim in self.hidden_dims:
            x = NormedLinear(dim, activation=mish, dtype=self.dtype)(x, train=train)
        y = nn.Dense(self.goal_representation_dim, dtype=self.dtype)(x)
        y = nn.LayerNorm(dtype=self.dtype)(y)
        # The projection, for the std hinge (goal_repr_min_std).
        self.sow('intermediates', 'y', y)

        stat_shape = (self.goal_representation_dim,)
        running_mean = self.variable(
            "batch_stats", "mean", jnp.zeros, stat_shape, self.dtype
        )
        running_var = self.variable(
            "batch_stats", "var", jnp.ones, stat_shape, self.dtype
        )
        running_count = self.variable(
            "batch_stats", "count", jnp.zeros, (), self.dtype
        )

        if (
            train
            and not self.is_initializing()
            and self.is_mutable_collection("batch_stats")
        ):
            reduce_axes = tuple(range(y.ndim - 1))
            batch_mean = jnp.mean(y, axis=reduce_axes)
            batch_var = jnp.var(y, axis=reduce_axes)
            mean_momentum = self.stats_momentum
            var_momentum = (
                self.stats_momentum if self.var_momentum is None
                else self.var_momentum
            )
            first = running_count.value == 0
            running_mean.value = jnp.where(
                first,
                batch_mean,
                (1.0 - mean_momentum) * running_mean.value
                + mean_momentum * batch_mean,
            )
            running_var.value = jnp.where(
                first,
                batch_var,
                (1.0 - var_momentum) * running_var.value
                + var_momentum * batch_var,
            )
            running_count.value = running_count.value + 1.0

        mean = jax.lax.stop_gradient(running_mean.value)
        std = jnp.sqrt(jax.lax.stop_gradient(running_var.value) + self.stats_eps)
        return self.scale * jnp.tanh((y - mean) / (std * self.scale))

class DoneHead(nn.Module):
    """Termination classifier on the latent: logit of P(episode ends at z)."""
    hidden_dims: Sequence[int]
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, z, train: bool = False):
        x = z
        for dim in self.hidden_dims:
            x = NormedLinear(dim, activation=mish, dtype=self.dtype)(x, train=train)
        return nn.Dense(1, dtype=self.dtype)(x)[..., 0]


def symlog(x):
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


def symexp(x):
    return jnp.sign(x) * (jnp.exp(jnp.abs(x)) - 1.0)


def two_hot(x, low: float, high: float, num_bins: int):
    x = jnp.clip(symlog(x), low, high)
    bin_size = (high - low) / (num_bins - 1)
    bin_pos = (x - low) / bin_size
    bin_idx = jnp.floor(bin_pos).astype(jnp.int32)
    bin_frac = bin_pos - bin_idx.astype(x.dtype)
    return (
        jax.nn.one_hot(bin_idx, num_bins) * (1.0 - bin_frac[..., None])
        + jax.nn.one_hot(bin_idx + 1, num_bins) * bin_frac[..., None]
    )


def two_hot_inv(logits, low: float, high: float, num_bins: int):
    probs = jax.nn.softmax(logits, axis=-1)
    bins = jnp.linspace(low, high, num_bins, dtype=logits.dtype)
    return symexp(jnp.sum(probs * bins, axis=-1))


def soft_crossentropy(logits, target, low: float, high: float, num_bins: int):
    target = two_hot(target, low, high, num_bins)
    return -jnp.sum(jax.nn.log_softmax(logits, axis=-1) * target, axis=-1)


def percentile_scale(x, prev_scale, tau: float = 0.01):
    pct = jnp.percentile(x.reshape(-1), jnp.array([5.0, 95.0]))
    scale = pct[1] - pct[0]
    return tau * scale + (1.0 - tau) * prev_scale

def logits_crossentropy(logits, target_logits):
    target_probs = jax.nn.softmax(
        jax.lax.stop_gradient(target_logits), axis=-1
    )
    return -jnp.sum(
        jax.nn.log_softmax(logits, axis=-1) * target_probs, axis=-1
    )


def tree_l2_norm(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    sq_norm = sum([jnp.sum(jnp.square(x)) for x in leaves])
    return jnp.sqrt(sq_norm + 1e-12)


class NormedLinear(nn.Module):
    features: int
    activation: Optional[Callable] = None
    dropout_rate: float = 0.0
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x, train: bool = False):
        x = nn.Dense(
            self.features,
            dtype=self.dtype,
        )(x)
        x = nn.LayerNorm(dtype=self.dtype)(x)
        if self.activation is not None:
            x = self.activation(x)
        if self.dropout_rate > 0.0:
            x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=not train)
        return x


class QHead(nn.Module):
    hidden_dims: Sequence[int]
    num_bins: int
    dropout_rate: float = 0.0
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs, action,final_goal, train: bool = False):
        x = jnp.concatenate([obs, action, final_goal], axis=-1)
        for i, dim in enumerate(self.hidden_dims):
            dropout_rate = self.dropout_rate if i == 0 else 0.0
            x = NormedLinear(
                dim,
                activation=mish,
                dropout_rate=dropout_rate,
                dtype=self.dtype,
            )(x, train=train)
        return nn.Dense(self.num_bins, dtype=self.dtype)(x)


class QEnsemble(nn.Module):
    hidden_dims: Sequence[int]
    num_bins: int
    num_q: int
    dropout_rate: float = 0.0
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs, action, final_goal, train: bool = False):
        q_head = nn.vmap(
            QHead,
            in_axes=None,
            out_axes=0,
            variable_axes={"params": 0},
            split_rngs={"params": True, "dropout": True},
            axis_size=self.num_q,
        )(
            hidden_dims=self.hidden_dims,
            num_bins=self.num_bins,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
        )
        # Passed positionally: nn.vmap ignores kwargs.
        return q_head(obs, action, final_goal, train)


class Actor(nn.Module):
    action_dim: int
    hidden_dims: Sequence[int]
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, z, desired_goal, train: bool = False):
        x = jnp.concatenate([z, desired_goal], axis=-1)
        for dim in self.hidden_dims:
            x = NormedLinear(dim, activation=mish, dtype=self.dtype)(x, train=train)
        x =  nn.Dense(
            2 * self.action_dim,
            dtype=self.dtype,
        )(x)
        mean, log_std = jnp.split(x, 2, axis=-1)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (jnp.tanh(log_std) + 1.0)
        return mean, log_std

class SAC_LATENT(Algorithm):
    """VALP's high level: SAC on an encoder latent, trained together with the latent
    dynamics, the goal representation, the imitator Q that trains it, and the
    termination head. The encoder, dynamics, goal representation and done head have
    planning copies (``ema_variables``) that the planner and the relabeling use."""

    #: Modules held fixed: not differentiated, not updated, and their planning copies
    #: equal to them.
    FROZEN_MODEL_KEYS: Tuple[str, ...] = ()

    def __init__(self, obs_dim=0, low_level_act_dim=0, subgoal_dim=6, hidden_dims=[256, 256, 256],
                 lr=3e-4, alpha_lr=7e-3, gamma=0.99, tau=0.005, alpha=1.0,
                 # None: -subgoal_dim.
                 target_entropy=3.0, reward_scale=1,
                 num_q: int = 5,
                num_target_q: int = 2,
                num_bins: int = 101,
                symlog_min: float = -10.0,
                symlog_max: float = 10.0,
                value_dropout: float = 0.01,
                value_scale_tau: float = 0.01,
                latent_dim=512,
                # Polyak rate of the planning copies.
                latent_tau: float = 0.005,
                # Width of the task goal.
                goal_dim=4,
                imitator_q_weight=1e-4,
                # Weight of the critic loss in the combined model loss.
                critic_loss_weight=0.001,
                goal_repr_scale=5.0,
                goal_repr_stats_momentum=0.01,
                goal_repr_var_momentum=0.001,
                # Termination head; False builds none.
                done_head: bool = True,
                done_loss_weight: float = 0.001,
                # Hinge goal_repr_std_weight * mean_d relu(min_std - std_batch(y_d)) on
                # the goal head's projection y; 0.0 is off.
                goal_repr_min_std: float = 0.05,
                goal_repr_std_weight: float = 0.001,
                ):
        self.obs_dim = obs_dim
        self.low_level_act_dim = low_level_act_dim
        self.subgoal_dim = subgoal_dim
        self.hidden_dims = hidden_dims
        self.gamma = gamma
        self.tau = tau
        self.alpha_value = alpha
        self.reward_scale = reward_scale
        self.num_q = num_q
        self.num_target_q = num_target_q
        self.num_bins = num_bins
        self.symlog_min = symlog_min
        self.symlog_max = symlog_max
        self.value_dropout = value_dropout
        self.value_scale_tau = value_scale_tau
        self.latent_dim = latent_dim
        self.latent_tau = float(latent_tau)
        # Modules with planning copies.
        self._ema_tracked_keys = ("encoder", "dynamics_model", "goal_representation_model")
        self.done_head = bool(done_head)
        self.done_loss_weight = float(done_loss_weight)
        self.goal_repr_min_std = float(goal_repr_min_std)
        self.goal_repr_std_weight = float(goal_repr_std_weight)
        if self.done_head:
            self._ema_tracked_keys = self._ema_tracked_keys + ("done_model",)
        self.goal_dim = goal_dim
        self.goal_representation_dim = subgoal_dim
        self.imitator_q_weight = imitator_q_weight
        self.critic_loss_weight = float(critic_loss_weight)
        self.goal_repr_scale = float(goal_repr_scale)
        if self.goal_repr_scale <= 0.0:
            raise ValueError("goal_repr_scale must be positive")
        self.goal_repr_stats_momentum = float(goal_repr_stats_momentum)
        if not 0.0 < self.goal_repr_stats_momentum <= 1.0:
            raise ValueError("goal_repr_stats_momentum must lie in (0, 1]")
        self.goal_repr_var_momentum = (
            None if goal_repr_var_momentum is None
            else float(goal_repr_var_momentum)
        )
        if (self.goal_repr_var_momentum is not None
                and not 0.0 < self.goal_repr_var_momentum <= 1.0):
            raise ValueError("goal_repr_var_momentum must be null or lie in (0, 1]")
        if target_entropy is None:
            self.target_entropy = -subgoal_dim
        else:
            self.target_entropy = target_entropy

        # Initialize networks
        self.actor = Actor(hidden_dims=hidden_dims, action_dim=subgoal_dim)
        self.critic = QEnsemble(hidden_dims=hidden_dims, num_q=num_q, num_bins=num_bins, dropout_rate=value_dropout)
        self.encoder = Encoder(hidden_dims=self.hidden_dims, latent_dim=self.latent_dim, simnorm_dim=8)
        self.dynamics_model = DynamicsModel(latent_dim=self.latent_dim, hidden_dims=[512,512,512,512], simnorm_dim=8)
        self.q_value_model = QHead(hidden_dims=self.hidden_dims, num_bins=self.num_bins)
        self.goal_representation_model = GoalRepresentationModel(
            hidden_dims=self.hidden_dims,
            goal_representation_dim=self.goal_representation_dim,
            scale=self.goal_repr_scale,
            stats_momentum=self.goal_repr_stats_momentum,
            var_momentum=self.goal_repr_var_momentum,
        )

        # Initialize optimizers
        self.encoder_opt = get_optimizer(lr)
        self.dynamics_model_opt = get_optimizer(lr)
        self.q_value_model_opt = get_optimizer(lr)
        self.goal_representation_model_opt = get_optimizer(lr)
        if self.done_head:
            self.done_model = DoneHead(hidden_dims=self.hidden_dims[:2])
            self.done_model_opt = get_optimizer(lr)

        self.actor_opt = get_optimizer(lr)
        self.critic_opt = get_optimizer(lr)
        self.alpha_opt = get_optimizer(alpha_lr)


    def _q_logits(self, critic_params, z, action, final_goal, key=None, use_train: bool = False):
        kwargs = {"train": use_train}
        if use_train and self.value_dropout > 0.0 and key is not None:
            kwargs["rngs"] = {"dropout": key}
        return self.critic.apply(critic_params, z, action, final_goal, **kwargs).astype(jnp.float32)

    def _q_values(self, critic_params, z, action, final_goal, key=None, use_train: bool = False):
        logits = self._q_logits(critic_params, z, action, final_goal, key=key, use_train=use_train)
        return two_hot_inv(logits, self.symlog_min, self.symlog_max, self.num_bins), logits

    def _reduce_target_q(self, q_values, key):
        if self.num_target_q == self.num_q:
            return q_values.min(axis=0)
        indices = jax.random.choice(key, self.num_q, shape=(self.num_target_q,), replace=False)
        return q_values[indices].min(axis=0)


    @staticmethod
    def _goal_repr_trainable(variables):
        """The goal head's trainable params, without its running statistics."""
        return {"params": variables["params"]}

    def init_train_state(self, cfg) -> TrainState:
        key = jax.random.PRNGKey(cfg.seed)
        key, encoder_key, actor_key, critic_key , goal_representation_model_key, q_value_model_key, dynamics_model_key = jax.random.split(key, 7)

        dummy_obs = jnp.zeros((1, self.obs_dim))

        encoder_params = self.encoder.init(encoder_key, dummy_obs)

        dummy_z = jnp.zeros((1, self.latent_dim))
        dummy_final_goal = jnp.zeros((1, self.goal_dim))
        dummy_subgoal = jnp.zeros((1, self.subgoal_dim))
        dummy_f = jnp.zeros((1, self.goal_representation_dim))

        actor_params = self.actor.init(actor_key, dummy_z, dummy_final_goal)
        critic_params = self.critic.init(critic_key, dummy_z, dummy_subgoal, dummy_final_goal)

        goal_representation_params = self.goal_representation_model.init(
            goal_representation_model_key, dummy_z
        )

        q_value_model_params = self.q_value_model.init(
            q_value_model_key, dummy_f, dummy_subgoal, dummy_final_goal)

        dummy_low_level_action = jnp.zeros((1, self.low_level_act_dim))
        dynamics_model_params = self.dynamics_model.init(dynamics_model_key, dummy_z, dummy_low_level_action)

        log_alpha = jnp.array([jnp.log(self.alpha_value)])

        variables = {
            'actor': actor_params,
            'critic': critic_params,
            'log_alpha': log_alpha,
            "value_scale": jnp.ones((1,), dtype=jnp.float32),
            'encoder': encoder_params,
            'dynamics_model': dynamics_model_params,
            'q_value_model': q_value_model_params,
            'goal_representation_model': goal_representation_params,
        }

        if self.done_head:
            done_key = jax.random.fold_in(jax.random.PRNGKey(cfg.seed), 7919)
            variables['done_model'] = self.done_model.init(done_key, dummy_z)

        # The critic's target, and the planning copies.
        ema_variables = {
            'critic': critic_params,
            'encoder': encoder_params,
            'dynamics_model': dynamics_model_params,
            'goal_representation_model': goal_representation_params,
            # Step of the last planning-copy refresh.
            'latent_refresh_step': jnp.asarray(-1, dtype=jnp.int32),
        }
        if self.done_head:
            ema_variables['done_model'] = variables['done_model']

        actor_opt_state = self.actor_opt.init(actor_params)
        critic_opt_state = self.critic_opt.init(critic_params)
        encoder_opt_state = self.encoder_opt.init(encoder_params)
        dynamics_model_opt_state = self.dynamics_model_opt.init(dynamics_model_params)
        q_value_model_opt_state = self.q_value_model_opt.init(q_value_model_params)
        goal_representation_model_opt_state = self.goal_representation_model_opt.init(
            self._goal_repr_trainable(goal_representation_params)
        )
        alpha_opt_state = self.alpha_opt.init(log_alpha)

        opt_state = {
            'actor': (actor_opt_state),
            'log_alpha': (alpha_opt_state),
            'critic': (critic_opt_state),
            'encoder': (encoder_opt_state),
            'dynamics_model': (dynamics_model_opt_state),
            'q_value_model': (q_value_model_opt_state),
            'goal_representation_model': (goal_representation_model_opt_state)
        }
        if self.done_head:
            opt_state['done_model'] = self.done_model_opt.init(variables['done_model'])

        return TrainState(
            variables=variables,
            ema_variables=ema_variables,
            opt_state=opt_state
        )

    def get_action(self, state,observation,desired_goal, key, deterministic=False):
        """Sample action from policy."""
        z = self.encoder.apply(state.variables['encoder'], observation)
        mean, log_std = self.actor.apply(state.variables['actor'], z,desired_goal)

        if deterministic:
            action = jnp.tanh(mean)
        else:
            std = jnp.exp(log_std)
            key, subkey = jax.random.split(key)
            noise = jax.random.normal(subkey, shape=mean.shape)
            action_unscaled = mean + std * noise
            action = jnp.tanh(action_unscaled)

        return action

    def _sample_action(self, actor_params, z, desired_goal,key):
        """Sample action and compute log probability."""
        mean, log_std = self.actor.apply(actor_params, z, desired_goal)
        std = jnp.exp(log_std)

        # Sample action
        noise = jax.random.normal(key, shape=mean.shape)
        action_unscaled = mean + std * noise
        action = jnp.tanh(action_unscaled)

        # Compute log probability with tanh correction
        log_prob = normal_log_prob(action_unscaled, mean, std)
        log_prob -= 2 * (jnp.log(2) - action_unscaled - jax.nn.softplus(-2 * action_unscaled))
        return action, log_prob.sum(axis=-1)

    def get_latent(self, state, obs):
        return self.encoder.apply(state.variables['encoder'], obs)

    def get_goal_representation(self, state, obs):
        """Encode observations into the learned goal space."""
        z = self.get_latent(state, obs)
        return self.goal_representation_model.apply(
            state.variables['goal_representation_model'], z
        )


    def split_high_level_obs(self, high_level_experience):
        """``(start_obs, final_obs, task_goal)`` of a sampled high-level batch."""
        start_obs = high_level_experience.start_obs
        final_obs = high_level_experience.final_obs
        return (start_obs[..., :self.obs_dim], final_obs[..., :self.obs_dim],
                start_obs[..., self.obs_dim:])

    def update(self, state, low_level_experience, high_level_experience, key, step,
               done_experience=None):
        """One update of every network. ``done_experience`` is the batch the done head
        trains on; required iff ``done_head``."""
        if self.done_head and done_experience is None:
            raise ValueError("done_head=True needs a done_experience batch")
        obs = low_level_experience.obs
        action = low_level_experience.action
        next_obs = low_level_experience.next_obs

        start_obs, final_obs, final_goal_high = self.split_high_level_obs(
            high_level_experience)
        start_goal = high_level_experience.start_goal

        high_reward = high_level_experience.reward
        done_high = high_level_experience.done.astype(jnp.float32)


        # Split keys
        key, actor_key , global_key = jax.random.split(key, 3)

        # Only the goal head's weights are differentiated; its running statistics
        # come back through the aux dict.
        goal_repr_variables = state.variables['goal_representation_model']
        goal_repr_stats = goal_repr_variables['batch_stats']
        model_params = {
            'encoder': state.variables['encoder'],
            'dynamics_model': state.variables['dynamics_model'],
            'q_value_model': state.variables['q_value_model'],
            'goal_representation_model': self._goal_repr_trainable(goal_repr_variables),
            'critic': state.variables['critic'],
        }
        if self.done_head:
            model_params['done_model'] = state.variables['done_model']
        frozen_model_params = {
            name: model_params.pop(name) for name in self.FROZEN_MODEL_KEYS
        }
        log_alpha = state.variables['log_alpha']

        def model_loss(params):
            params = {**frozen_model_params, **params}

            _, action_key, target_q_key1, target_q_key2, value_dropout_key = jax.random.split(global_key, 5)

            z = self.encoder.apply(params['encoder'], obs)

            z_next_target = self.encoder.apply(params['encoder'], next_obs)
            z_next_target = jax.lax.stop_gradient(z_next_target)

            z_next_pred = self.dynamics_model.apply(params['dynamics_model'], z, action)

            # One-step dynamics loss, in latent units.
            loss_dyn = jnp.mean(jnp.square(z_next_pred - z_next_target))

            z_start = self.encoder.apply(params['encoder'], start_obs)
            target_q_values, target_q_logits = self._q_values(
            params['critic'], z_start, start_goal,final_goal_high, key=target_q_key1
            )
            if self.num_target_q < self.num_q:
                target_indices = jax.random.choice(
                    target_q_key1,
                    self.num_q,
                    shape=(self.num_target_q,),
                    replace=False,
                )
                target_q_values = target_q_values[target_indices]
                target_q_logits = target_q_logits[target_indices]

            min_q_indices = jnp.argmin(target_q_values, axis=0)
            critic_selector = jnp.moveaxis(
                jax.nn.one_hot(
                    min_q_indices, target_q_values.shape[0], dtype=target_q_logits.dtype
                ),
                -1,
                0,
            )
            target = jnp.sum(
                target_q_logits * critic_selector[..., None], axis=0
            )
            target = jax.lax.stop_gradient(target)

            # The imitator Q on f(z), fit to the critic's logits; train=True folds this
            # batch into the head's running statistics.
            f, goal_repr_mutated = self.goal_representation_model.apply(
                {
                    **params['goal_representation_model'],
                    'batch_stats': goal_repr_stats,
                },
                z_start,
                train=True,
                mutable=['batch_stats'],
            )
            new_goal_repr_stats = goal_repr_mutated['batch_stats']
            q_logits = self.q_value_model.apply(
                params['q_value_model'], f, start_goal, final_goal_high, train=True
            )
            loss_q_value = logits_crossentropy(q_logits, target).mean()
            f_var = jnp.mean(jnp.var(f, axis=0))
            f_std = jnp.mean(jnp.std(f, axis=0))
            f_norm = jnp.mean(jnp.linalg.norm(f, axis=-1))
            f_sat_ratio = jnp.mean(
                (jnp.abs(f) > 0.95 * self.goal_repr_scale).astype(
                    jnp.float32
                )
            )
            q_logits_mean = q_logits.mean()
            q_logits_std = q_logits.std()
            q_probs = jax.nn.softmax(q_logits, axis=-1)
            q_logits_entropy = -jnp.mean(
                jnp.sum(q_probs * jnp.log(q_probs + 1e-8), axis=-1)
            )
            target_probs = jax.nn.softmax(target, axis=-1)
            target_entropy = -jnp.mean(
                jnp.sum(target_probs * jnp.log(target_probs + 1e-8), axis=-1)
            )
            target_q_ensemble_std = jnp.mean(jnp.std(target_q_values, axis=0))

            z_start_obs = self.encoder.apply(params['encoder'], start_obs)
            z_final_obs = self.encoder.apply(params['encoder'], final_obs)

            # Sample next actions from current policy
            next_action, next_log_prob = self._sample_action(
                state.variables['actor'], z_final_obs,final_goal_high ,action_key)
            next_action = jax.lax.stop_gradient(next_action)

            # Target Q-values
            target_q_values, _ = self._q_values(
                    state.ema_variables['critic'], z_final_obs, next_action, final_goal_high, key = target_q_key2
                )

            target_q = self._reduce_target_q(target_q_values, target_q_key2)
            alpha = jnp.exp(log_alpha)
            target_q = target_q - alpha * next_log_prob
            td_target = jax.lax.stop_gradient(
                self.reward_scale * high_reward
                + (1.0 - done_high) * self.gamma * target_q
            )
            q_logits = self._q_logits(
                params['critic'], z_start_obs, start_goal, final_goal_high, key = value_dropout_key, use_train = True
            )

            critic_loss = soft_crossentropy(q_logits, td_target, self.symlog_min, self.symlog_max, self.num_bins).mean()
            critic_q_values = two_hot_inv(q_logits, self.symlog_min, self.symlog_max, self.num_bins)
            critic_q_ensemble_std = jnp.mean(jnp.std(critic_q_values, axis=0))
            critic_q_std = jnp.std(critic_q_values)
            critic_q_abs_mean = jnp.mean(jnp.abs(critic_q_values))
            critic_probs = jax.nn.softmax(q_logits, axis=-1)
            critic_logits_entropy = -jnp.mean(
                jnp.sum(critic_probs * jnp.log(critic_probs + 1e-8), axis=-1)
            )

            # Combined single loss
            total_loss = (loss_dyn + self.imitator_q_weight * loss_q_value
                          + self.critic_loss_weight * critic_loss)

            std_info = {}
            if self.goal_repr_min_std > 0.0:
                _, inter = self.goal_representation_model.apply(
                    {
                        **params['goal_representation_model'],
                        'batch_stats': goal_repr_stats,
                    },
                    jax.lax.stop_gradient(z_start),
                    train=False,
                    mutable=['intermediates'],
                )
                y_raw = inter['intermediates']['y'][0]
                y_std = jnp.sqrt(jnp.var(y_raw, axis=0) + 1e-8)
                loss_std = jnp.mean(jax.nn.relu(self.goal_repr_min_std - y_std))
                total_loss = total_loss + self.goal_repr_std_weight * loss_std
                std_info = {
                    'goal_repr_std_loss': loss_std,
                    'goal_repr_y_std_min': jnp.min(y_std),
                }

            done_info = {}
            if self.done_head:
                # BCE on the encoded next state and on the dynamics' prediction of it.
                d_label = done_experience.done.astype(jnp.float32)
                z_d = self.encoder.apply(params['encoder'], done_experience.obs)
                z_d_next = self.encoder.apply(params['encoder'], done_experience.next_obs)
                z_d_next_pred = self.dynamics_model.apply(
                    params['dynamics_model'], z_d, done_experience.action)
                logit_enc = self.done_model.apply(params['done_model'], z_d_next)
                logit_pred = self.done_model.apply(params['done_model'], z_d_next_pred)
                loss_done = 0.5 * (
                    optax.sigmoid_binary_cross_entropy(logit_enc, d_label).mean()
                    + optax.sigmoid_binary_cross_entropy(logit_pred, d_label).mean()
                )
                total_loss = total_loss + self.done_loss_weight * loss_done
                p_enc = jax.nn.sigmoid(logit_enc)
                p_pred = jax.nn.sigmoid(logit_pred)
                n_pos = d_label.sum()
                n_neg = (1.0 - d_label).sum()
                done_info = {
                    'done_loss': loss_done,
                    'done_pos_frac': d_label.mean(),
                    'done_p_pos': jnp.where(n_pos > 0, (p_enc * d_label).sum() / jnp.maximum(n_pos, 1.0), 0.0),
                    'done_p_neg': (p_enc * (1.0 - d_label)).sum() / jnp.maximum(n_neg, 1.0),
                    'done_p_pred_pos': jnp.where(n_pos > 0, (p_pred * d_label).sum() / jnp.maximum(n_pos, 1.0), 0.0),
                    'done_p_pred_neg': (p_pred * (1.0 - d_label)).sum() / jnp.maximum(n_neg, 1.0),
                }

            z_var = jnp.mean(jnp.var(z, axis=0))
            z_std = jnp.mean(jnp.std(z, axis=0))
            z_next_target_var = jnp.mean(jnp.var(z_next_target, axis=0))
            z_dyn_pred_var = jnp.mean(jnp.var(z_next_pred, axis=0))
            z_norm = jnp.mean(jnp.linalg.norm(z, axis=-1))

            info = {
                'loss_dyn': loss_dyn,
                'loss_q_value': loss_q_value,
                'total_loss': total_loss,
                'z_var': z_var,
                'z_std': z_std,
                'z_next_target_var': z_next_target_var,
                'z_dyn_pred_var': z_dyn_pred_var,
                'z_norm': z_norm,
                'critic_loss': critic_loss,
                'td_target': td_target.mean(),
                'target_q': target_q.mean(),
                'goal_repr_var': f_var,
                'goal_repr_std': f_std,
                'goal_repr_norm': f_norm,
                'goal_repr_sat_ratio': f_sat_ratio,
                'q_value_logits_mean': q_logits_mean,
                'q_value_logits_std': q_logits_std,
                'q_value_logits_entropy': q_logits_entropy,
                'target_logits_entropy': target_entropy,
                'target_q_ensemble_std': target_q_ensemble_std,
                'critic_q_ensemble_std': critic_q_ensemble_std,
                'critic_q_std': critic_q_std,
                'critic_q_abs_mean': critic_q_abs_mean,
                'critic_logits_entropy': critic_logits_entropy,
                'actor_z':z_start_obs,
                'goal_repr_stats': new_goal_repr_stats,
                **done_info,
                **std_info,
            }
            return total_loss, info

        (total_loss, model_info), model_grads = jax.value_and_grad(model_loss, has_aux=True)(model_params)
        new_goal_repr_stats = model_info.pop("goal_repr_stats")
        for name, label in (("encoder", "encoder"), ("dynamics_model", "dynamics"),
                            ("q_value_model", "q_value"),
                            ("goal_representation_model", "goal_repr"),
                            ("critic", "critic"), ("done_model", "done")):
            if name in model_grads:
                model_info[f"{label}_grad_norm"] = tree_l2_norm(model_grads[name])
        new_variables = dict(state.variables)
        new_opt_state = dict(state.opt_state)
        update_order = [("encoder", self.encoder_opt),("dynamics_model", self.dynamics_model_opt),('q_value_model', self.q_value_model_opt),('goal_representation_model', self.goal_representation_model_opt), ("critic", self.critic_opt)]
        if self.done_head:
            update_order.append(("done_model", self.done_model_opt))
        update_order = [(name, opt) for name, opt in update_order if name in model_params]

        for name, optimizer in update_order:
            updates, new_opt_state[name] = optimizer.update(
                model_grads[name], state.opt_state[name], model_params[name]
            )
            new_variables[name] = optax.apply_updates(model_params[name], updates)

        new_variables['goal_representation_model'] = {
            **new_variables['goal_representation_model'],
            'batch_stats': new_goal_repr_stats,
        }
        model_info["goal_repr_running_sigma"] = jnp.mean(
            jnp.sqrt(new_goal_repr_stats['var'] + 1e-12)
        )
        model_info["goal_repr_running_mu_abs"] = jnp.mean(
            jnp.abs(new_goal_repr_stats['mean'])
        )

        actor_z = jax.lax.stop_gradient(model_info["actor_z"])
        model_info.pop("actor_z")
        def actor_loss_fn(actor_params):
            """Compute actor loss."""
            _, value_dropout_key, action_key = jax.random.split(actor_key,3)
            action, log_prob = self._sample_action(actor_params, actor_z, final_goal_high,action_key)

            # Q-values
            q, _ = self._q_values(
                    new_variables['critic'], actor_z, action, final_goal_high, key = value_dropout_key, use_train = True
                )

            q_mean = q.mean(axis=0)

            new_scale = jnp.maximum(
                percentile_scale(q_mean, state.variables['value_scale'], tau=self.value_scale_tau),
                1.0,
            )

            alpha = jnp.exp(log_alpha)
            actor_loss = (alpha * log_prob - q_mean / jax.lax.stop_gradient(new_scale)).mean()

            info = {
                'actor_loss': actor_loss,
                'entropy': -log_prob.mean(),
                'alpha': alpha,
                'q_mean': q_mean.mean(),
                'value_scale': new_scale
            }

            return actor_loss, (info, log_prob)

        (actor_loss, actor_aux), actor_grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(new_variables["actor"])
        actor_info, log_prob = actor_aux
        actor_info["actor_grad_norm"] = tree_l2_norm(actor_grads)
        actor_updates, new_opt_state["actor"] = self.actor_opt.update(
            actor_grads, state.opt_state["actor"], new_variables["actor"]
        )
        new_variables["actor"] = optax.apply_updates(new_variables["actor"], actor_updates)
        new_variables["value_scale"] = actor_info["value_scale"]

        # Critic target.
        target_critic_params = delay_target_update(
            step, new_variables['critic'], state.ema_variables['critic'], tau=self.tau)

        # Planning copies; a frozen module's copy stays equal to it.
        new_ema_variables = {
            'critic': target_critic_params,
            'latent_refresh_step': jnp.asarray(
                step, dtype=state.ema_variables['latent_refresh_step'].dtype),
            **{
                key_name: state.ema_variables[key_name]
                if key_name in self.FROZEN_MODEL_KEYS
                else optax.incremental_update(
                    new_variables[key_name], state.ema_variables[key_name],
                    self.latent_tau,
                )
                for key_name in self._ema_tracked_keys
            },
        }

        # Temperature.
        def alpha_loss(alpha_params):
            alpha_loss = -(alpha_params * (log_prob + self.target_entropy)).mean()
            return alpha_loss, {'alpha_loss': alpha_loss}

        (alpha_loss_value, alpha_info), alpha_grads = jax.value_and_grad(alpha_loss, has_aux=True)(new_variables["log_alpha"])
        alpha_info["alpha_grad_norm"] = tree_l2_norm(alpha_grads)
        alpha_updates, new_opt_state["log_alpha"] = self.alpha_opt.update(
            alpha_grads, state.opt_state["log_alpha"], new_variables["log_alpha"]
        )
        new_variables["log_alpha"] = optax.apply_updates(new_variables["log_alpha"], alpha_updates)

        # Assemble new state
        state = state.replace(variables=new_variables,
                              ema_variables=new_ema_variables,
                              opt_state=new_opt_state)
        # Collect info
        info = {**model_info, **actor_info, **alpha_info}
        debug_metric_keys = (
            "z_var",
            "z_std",
            "z_next_target_var",
            "z_dyn_pred_var",
            "z_norm",
            "goal_repr_var",
            "goal_repr_std",
            "goal_repr_norm",
            "goal_repr_sat_ratio",
            "goal_repr_running_sigma",
            "goal_repr_running_mu_abs",
            "q_value_logits_mean",
            "q_value_logits_std",
            "q_value_logits_entropy",
            "target_logits_entropy",
            "target_q_ensemble_std",
            "critic_q_ensemble_std",
            "critic_q_std",
            "critic_q_abs_mean",
            "critic_logits_entropy",
            "encoder_grad_norm",
            "dynamics_grad_norm",
            "q_value_grad_norm",
            "goal_repr_grad_norm",
            "critic_grad_norm",
            "actor_grad_norm",
            "alpha_grad_norm",
            "done_loss",
            "done_pos_frac",
            "done_p_pos",
            "done_p_neg",
            "done_p_pred_pos",
            "done_p_pred_neg",
            "done_grad_norm",
            "goal_repr_std_loss",
            "goal_repr_y_std_min",
        )
        debug_info = {f"debug/{k}": info[k] for k in debug_metric_keys if k in info}
        info = {**info, **debug_info}

        return state, info
