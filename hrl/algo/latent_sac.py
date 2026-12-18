import jax
import jax.numpy as jnp
import optax
import flax.linen as nn
from typing import Callable, Sequence, Optional
from .common import Algorithm, TrainState
from .networks import mish
from hrl.utils.misc import get_optimizer, normal_log_prob

LOG_STD_MIN = -10.0
LOG_STD_MAX = 2.0


class SimNorm(nn.Module):
    dim: int = 8

    @nn.compact
    def __call__(self, x):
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
    simnorm_dim: int
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, z, action, train: bool = False):
        x = jnp.concatenate([z, action], axis=-1)
        for dim in self.hidden_dims:
            x = NormedLinear(dim, activation=mish, dtype=self.dtype)(x, train=train)
        x = NormedLinear(self.latent_dim, activation=None, dtype=self.dtype)(x, train=train)
        return SimNorm(self.simnorm_dim)(x)


class GoalRepresentationModel(nn.Module):
    """Goal representation ``f(z) = c * tanh((y - mu) / (sigma * c))``.

    ``y`` is a LayerNormed projection of an MLP of ``z``; ``mu`` and ``sigma`` are running
    per-dimension statistics of ``y`` (seeded from the first training batch), so ``f`` is
    bounded to ``[-c, c]``. The statistics are updated only when ``train`` is set and
    ``batch_stats`` is mutable.
    """

    hidden_dims: Sequence[int]
    goal_representation_dim: int
    scale: float
    stats_momentum: float
    stats_eps: float = 1e-6
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, z, train: bool = False):
        x = z
        for dim in self.hidden_dims:
            x = NormedLinear(dim, activation=mish, dtype=self.dtype)(x, train=train)
        y = nn.Dense(self.goal_representation_dim, dtype=self.dtype)(x)
        y = nn.LayerNorm(dtype=self.dtype)(y)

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
            momentum = self.stats_momentum
            first = running_count.value == 0
            running_mean.value = jnp.where(
                first,
                batch_mean,
                (1.0 - momentum) * running_mean.value + momentum * batch_mean,
            )
            running_var.value = jnp.where(
                first,
                batch_var,
                (1.0 - momentum) * running_var.value + momentum * batch_var,
            )
            running_count.value = running_count.value + 1.0

        mean = jax.lax.stop_gradient(running_mean.value)
        std = jnp.sqrt(jax.lax.stop_gradient(running_var.value) + self.stats_eps)
        return self.scale * jnp.tanh((y - mean) / (std * self.scale))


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
    def __call__(self, obs, action, final_goal, train: bool = False):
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
        # nn.vmap does not forward keyword arguments.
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
        x = nn.Dense(
            2 * self.action_dim,
            dtype=self.dtype,
        )(x)
        mean, log_std = jnp.split(x, 2, axis=-1)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (jnp.tanh(log_std) + 1.0)
        return mean, log_std


class SAC_LATENT(Algorithm):
    """VALP's high level and its learned model.

    A SAC actor and distributional critic ensemble on the encoder's latent, trained
    together with the latent dynamics model, the goal representation ``f(z)`` and an
    imitator Q on ``f(z)`` that is distilled from the critic. The planner and the
    off-policy correction use Polyak-averaged copies (``ema_variables``) of the encoder,
    dynamics model and goal representation.
    """

    def __init__(self, obs_dim, low_level_act_dim, goal_dim, subgoal_dim=30,
                 hidden_dims=[256, 256, 256], lr=3e-4, alpha_lr=7e-3, gamma=0.99,
                 tau=0.005, alpha=1.0, auto_alpha=True, reward_scale=1,
                 num_q: int = 5,
                 num_target_q: int = 2,
                 num_bins: int = 101,
                 symlog_min: float = -10.0,
                 symlog_max: float = 10.0,
                 value_dropout: float = 0.01,
                 value_scale_tau: float = 0.01,
                 latent_dim=512,
                 latent_tau: float = 0.005,
                 imitator_q_weight=0.0001,
                 goal_repr_scale=3.0,
                 goal_repr_stats_momentum=0.001,
                 ):
        self.obs_dim = obs_dim
        self.low_level_act_dim = low_level_act_dim
        self.subgoal_dim = subgoal_dim
        self.hidden_dims = hidden_dims
        self.gamma = gamma
        self.tau = tau
        self.alpha_value = alpha
        self.auto_alpha = auto_alpha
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
        # The modules the planner reads, kept as Polyak-averaged copies.
        self._ema_tracked_keys = ("encoder", "dynamics_model", "goal_representation_model")
        self.goal_dim = goal_dim
        self.goal_representation_dim = subgoal_dim
        self.imitator_q_weight = imitator_q_weight
        self.goal_repr_scale = float(goal_repr_scale)
        self.goal_repr_stats_momentum = float(goal_repr_stats_momentum)
        self.target_entropy = -subgoal_dim

        self.actor = Actor(hidden_dims=hidden_dims, action_dim=subgoal_dim)
        self.critic = QEnsemble(hidden_dims=hidden_dims, num_q=num_q, num_bins=num_bins, dropout_rate=value_dropout)
        self.encoder = Encoder(hidden_dims=self.hidden_dims, latent_dim=self.latent_dim, simnorm_dim=8)
        self.dynamics_model = DynamicsModel(latent_dim=self.latent_dim, hidden_dims=[512, 512, 512, 512], simnorm_dim=8)
        self.q_value_model = QHead(hidden_dims=self.hidden_dims, num_bins=self.num_bins)
        self.goal_representation_model = GoalRepresentationModel(
            hidden_dims=self.hidden_dims,
            goal_representation_dim=self.goal_representation_dim,
            scale=self.goal_repr_scale,
            stats_momentum=self.goal_repr_stats_momentum,
        )

        self.encoder_opt = get_optimizer(lr)
        self.dynamics_model_opt = get_optimizer(lr)
        self.q_value_model_opt = get_optimizer(lr)
        self.goal_representation_model_opt = get_optimizer(lr)
        self.actor_opt = get_optimizer(lr)
        self.critic_opt = get_optimizer(lr)
        self.alpha_opt = get_optimizer(alpha_lr) if self.auto_alpha else None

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
        """The goal representation's weights, without its running statistics."""
        return {"params": variables["params"]}

    def init_train_state(self, cfg) -> TrainState:
        key = jax.random.PRNGKey(cfg.seed)
        key, encoder_key, actor_key, critic_key, goal_representation_model_key, q_value_model_key, dynamics_model_key = jax.random.split(key, 7)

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

        if self.auto_alpha:
            log_alpha = jnp.array([jnp.log(self.alpha_value)])
        else:
            log_alpha = None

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

        # Target critic, and the planner's copies of the encoder, dynamics model and
        # goal representation. `latent_refresh_step` is the step they were last updated.
        ema_variables = {
            'critic': critic_params,
            'encoder': encoder_params,
            'dynamics_model': dynamics_model_params,
            'goal_representation_model': goal_representation_params,
            'latent_refresh_step': jnp.asarray(-1, dtype=jnp.int32),
        }

        opt_state = {
            'actor': self.actor_opt.init(actor_params),
            'log_alpha': self.alpha_opt.init(log_alpha) if self.auto_alpha else None,
            'critic': self.critic_opt.init(critic_params),
            'encoder': self.encoder_opt.init(encoder_params),
            'dynamics_model': self.dynamics_model_opt.init(dynamics_model_params),
            'q_value_model': self.q_value_model_opt.init(q_value_model_params),
            'goal_representation_model': self.goal_representation_model_opt.init(
                self._goal_repr_trainable(goal_representation_params)
            ),
        }

        return TrainState(
            variables=variables,
            ema_variables=ema_variables,
            opt_state=opt_state
        )

    def get_action(self, state, observation, desired_goal, key, deterministic=False):
        z = self.encoder.apply(state.variables['encoder'], observation)
        mean, log_std = self.actor.apply(state.variables['actor'], z, desired_goal)

        if deterministic:
            action = jnp.tanh(mean)
        else:
            std = jnp.exp(log_std)
            key, subkey = jax.random.split(key)
            noise = jax.random.normal(subkey, shape=mean.shape)
            action = jnp.tanh(mean + std * noise)
        return action

    def _sample_action(self, actor_params, z, desired_goal, key):
        """Sample a tanh-squashed action and its log probability."""
        mean, log_std = self.actor.apply(actor_params, z, desired_goal)
        std = jnp.exp(log_std)

        noise = jax.random.normal(key, shape=mean.shape)
        action_unscaled = mean + std * noise
        action = jnp.tanh(action_unscaled)

        log_prob = normal_log_prob(action_unscaled, mean, std)
        log_prob -= 2 * (jnp.log(2) - action_unscaled - jax.nn.softplus(-2 * action_unscaled))
        return action, log_prob.sum(axis=-1)

    def get_latent(self, state, obs):
        return self.encoder.apply(state.variables['encoder'], obs)

    def get_goal_representation(self, state, obs):
        z = self.get_latent(state, obs)
        return self.goal_representation_model.apply(
            state.variables['goal_representation_model'], z
        )

    def update(self, state, low_level_experience, high_level_experience, key, step):
        obs = low_level_experience.obs
        action = low_level_experience.action
        next_obs = low_level_experience.next_obs

        start_obs = high_level_experience.start_obs
        final_goal_high = start_obs[..., self.obs_dim:]
        start_obs = start_obs[..., :self.obs_dim]
        start_goal = high_level_experience.start_goal

        final_obs = high_level_experience.final_obs
        final_obs = final_obs[..., :self.obs_dim]
        high_reward = high_level_experience.reward
        done_high = high_level_experience.done.astype(jnp.float32)

        key, actor_key, global_key = jax.random.split(key, 3)

        # Only the goal representation's weights are differentiated; its running
        # statistics are updated from this batch and returned through the aux dict.
        goal_repr_variables = state.variables['goal_representation_model']
        goal_repr_stats = goal_repr_variables['batch_stats']
        model_params = {
            'encoder': state.variables['encoder'],
            'dynamics_model': state.variables['dynamics_model'],
            'q_value_model': state.variables['q_value_model'],
            'goal_representation_model': self._goal_repr_trainable(goal_repr_variables),
            'critic': state.variables['critic'],
        }
        log_alpha = state.variables['log_alpha'] if self.auto_alpha else jnp.log(self.alpha_value)

        def model_loss(params):
            global_key2, action_key, target_q_key1, target_q_key2, value_dropout_key = jax.random.split(global_key, 5)

            # Latent dynamics.
            z = self.encoder.apply(params['encoder'], obs)
            z_next_target = jax.lax.stop_gradient(
                self.encoder.apply(params['encoder'], next_obs))
            z_next_pred = self.dynamics_model.apply(params['dynamics_model'], z, action)
            loss_dyn = jnp.mean(jnp.square(z_next_pred - z_next_target))

            # Imitator Q on f(z): distilled from the critic's lowest-valued member.
            z_start_obs_sg = self.encoder.apply(params['encoder'], start_obs)
            target_q_values, target_q_logits = self._q_values(
                params['critic'], z_start_obs_sg, start_goal, final_goal_high, key=target_q_key1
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

            f, goal_repr_mutated = self.goal_representation_model.apply(
                {
                    **params['goal_representation_model'],
                    'batch_stats': goal_repr_stats,
                },
                z_start_obs_sg,
                train=True,
                mutable=['batch_stats'],
            )
            new_goal_repr_stats = goal_repr_mutated['batch_stats']
            q_logits = self.q_value_model.apply(
                params['q_value_model'], f, start_goal, final_goal_high, train=True
            )
            loss_q_value = logits_crossentropy(q_logits, target).mean()

            # High-level critic.
            z_start_obs = self.encoder.apply(params['encoder'], start_obs)
            z_final_obs = self.encoder.apply(params['encoder'], final_obs)

            next_action, next_log_prob = self._sample_action(
                state.variables['actor'], z_final_obs, final_goal_high, action_key)
            next_action = jax.lax.stop_gradient(next_action)

            target_q_values, _ = self._q_values(
                state.ema_variables['critic'], z_final_obs, next_action, final_goal_high, key=target_q_key2
            )
            target_q = self._reduce_target_q(target_q_values, target_q_key2)
            alpha = jnp.exp(
                log_alpha) if log_alpha is not None else self.alpha_value
            target_q = target_q - alpha * next_log_prob
            td_target = jax.lax.stop_gradient(
                self.reward_scale * high_reward
                + (1.0 - done_high) * self.gamma * target_q
            )
            q_logits = self._q_logits(
                params['critic'], z_start_obs, start_goal, final_goal_high, key=value_dropout_key, use_train=True
            )
            critic_loss = soft_crossentropy(q_logits, td_target, self.symlog_min, self.symlog_max, self.num_bins).mean()

            total_loss = loss_dyn + self.imitator_q_weight * loss_q_value + 0.001 * critic_loss

            info = {
                'loss_dyn': loss_dyn,
                'loss_q_value': loss_q_value,
                'total_loss': total_loss,
                'critic_loss': critic_loss,
                'td_target': td_target.mean(),
                'target_q': target_q.mean(),
                'actor_z': z_start_obs,
                'goal_repr_stats': new_goal_repr_stats,
            }
            return total_loss, info

        (total_loss, model_info), model_grads = jax.value_and_grad(model_loss, has_aux=True)(model_params)
        new_goal_repr_stats = model_info.pop("goal_repr_stats")
        new_variables = dict(state.variables)
        new_opt_state = dict(state.opt_state)
        update_order = [("encoder", self.encoder_opt), ("dynamics_model", self.dynamics_model_opt), ('q_value_model', self.q_value_model_opt), ('goal_representation_model', self.goal_representation_model_opt), ("critic", self.critic_opt)]

        for name, optimizer in update_order:
            updates, new_opt_state[name] = optimizer.update(
                model_grads[name], state.opt_state[name], model_params[name]
            )
            new_variables[name] = optax.apply_updates(model_params[name], updates)

        new_variables['goal_representation_model'] = {
            **new_variables['goal_representation_model'],
            'batch_stats': new_goal_repr_stats,
        }

        actor_z = jax.lax.stop_gradient(model_info.pop("actor_z"))

        def actor_loss_fn(actor_params):
            actor_key2, value_dropout_key, action_key = jax.random.split(actor_key, 3)
            action, log_prob = self._sample_action(actor_params, actor_z, final_goal_high, action_key)

            q, _ = self._q_values(
                new_variables['critic'], actor_z, action, final_goal_high, key=value_dropout_key, use_train=True
            )
            q_mean = q.mean(axis=0)

            new_scale = jnp.maximum(
                percentile_scale(q_mean, state.variables['value_scale'], tau=self.value_scale_tau),
                1.0,
            )

            alpha = jnp.exp(
                log_alpha) if log_alpha is not None else self.alpha_value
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
        actor_updates, new_opt_state["actor"] = self.actor_opt.update(
            actor_grads, state.opt_state["actor"], new_variables["actor"]
        )
        new_variables["actor"] = optax.apply_updates(new_variables["actor"], actor_updates)
        new_variables["value_scale"] = actor_info["value_scale"]

        # Polyak updates of the target critic and of the planner's copies (with the goal
        # representation's running statistics).
        new_ema_variables = {
            'critic': optax.incremental_update(
                new_variables['critic'], state.ema_variables['critic'], self.tau),
            'latent_refresh_step': jnp.asarray(
                step, dtype=state.ema_variables['latent_refresh_step'].dtype),
            **{
                key_name: optax.incremental_update(
                    new_variables[key_name], state.ema_variables[key_name], self.latent_tau)
                for key_name in self._ema_tracked_keys
            },
        }

        alpha_info = {}
        if self.auto_alpha:
            def alpha_loss(alpha_params):
                alpha_loss = -(alpha_params * (log_prob + self.target_entropy)).mean()
                return alpha_loss, {'alpha_loss': alpha_loss}

            (alpha_loss_value, alpha_info), alpha_grads = jax.value_and_grad(alpha_loss, has_aux=True)(new_variables["log_alpha"])
            alpha_updates, new_opt_state["log_alpha"] = self.alpha_opt.update(
                alpha_grads, state.opt_state["log_alpha"], new_variables["log_alpha"]
            )
            new_variables["log_alpha"] = optax.apply_updates(new_variables["log_alpha"], alpha_updates)

        state = state.replace(variables=new_variables,
                              ema_variables=new_ema_variables,
                              opt_state=new_opt_state)
        return state, {**model_info, **actor_info, **alpha_info}
