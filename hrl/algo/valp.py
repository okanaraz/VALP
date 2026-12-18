"""VALP: a learned high level over latent-space iCEM planning.

* High level: SAC over ``[observation, desired_goal]``
  (:class:`hrl.algo.latent_sac.SAC_LATENT`) emits a displacement in the learned goal
  space; the subgoal is the current goal representation plus that displacement.
* Low level: at every environment step, iCEM (Pinneri et al., 2021) plans through the
  learned latent dynamics so that the goal representation at the end of the segment
  reaches the subgoal, and the first action is executed. The planner uses the target
  copies (``ema_variables``) of the encoder, dynamics model and goal-representation head.
* Off-policy correction: the displacement of each sampled high-level segment is
  relabeled (``relabel_high_level_experience``).
"""

import os.path as op
from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from hrl.utils.buffer import (Experience, ExperienceReplayBuffer, HighLevelExperience,
                              HighLevelReplayBuffer)
from hrl.utils.vec_env import elapsed_steps
from .common import TrainState
from .latent_sac import SAC_LATENT


def _colored_noise_spectrum(horizon, beta):
    """Per-frequency amplitudes and normaliser for noise with PSD ~ 1/f^beta.

    Returns ``(s_scale, sigma)``: ``s_scale`` scales the ``horizon//2 + 1`` rfft bins
    and ``sigma`` normalises the inverse transform to unit variance.
    """
    frequencies = np.fft.rfftfreq(horizon)
    s_scale = frequencies.astype(np.float64).copy()
    fmin = 1.0 / horizon
    n_below = int(np.sum(s_scale < fmin))
    if n_below and n_below < s_scale.size:
        s_scale[:n_below] = s_scale[n_below]
    s_scale = s_scale ** (-beta / 2.0)

    weights = s_scale[1:].copy()
    weights[-1] *= (1 + (horizon % 2)) / 2.0
    sigma = 2.0 * np.sqrt(np.sum(weights ** 2)) / horizon
    return np.asarray(s_scale, dtype=np.float32), float(sigma)


class VALP:
    """VALP: SAC high level, latent-space iCEM low level.

    The defaults are ``configs/algo/valp.yaml``.

    Parameters
    ----------
    obs_dim, act_dim:
        Observation and action dimensions.
    hidden_dims:
        Hidden layer sizes of the encoder, actor, critics and goal-representation head.
    gamma, tau, lr, alpha, alpha_lr, auto_alpha:
        SAC hyperparameters of the high level.
    high_buffer_size, low_buffer_size:
        Replay buffer capacities.
    high_level_reward_scale:
        Scale of the summed segment reward in the high-level TD target.
    horizon:
        Segment length H: environment steps per subgoal.
    subgoal_dim:
        Dimension of the learned goal space and of the high-level action.
    goal_dim:
        Desired-goal dimension; ``None`` means ``obs_dim``.
    num_of_candidates, relabel_noise_std:
        Number and std of the Gaussian candidates of the off-policy correction.
    mppi_population_size, mppi_elite_size, mppi_num_iterations:
        iCEM population size, elite-set size and iterations per solve.
    mppi_alpha:
        Momentum of the sampling distribution.
    mppi_init_var:
        Initial variance of the sampling distribution: a scalar or one value per
        action dimension.
    mppi_colored_noise_beta:
        Exponent of the colored sampling noise (PSD ~ 1/f^beta; 0 is white noise).
    mppi_population_decay:
        Population decay factor per iteration.
    mppi_keep_elites_fraction:
        Fraction of the elite set carried into the next iteration.
    mppi_add_mean_to_samples:
        Also score the distribution mean in the last iteration.
    mppi_shift_elites_fraction:
        Fraction of the elite set carried, shifted one step, into the next solve.
    mppi_warm_start_mean:
        Start each solve from the previous solve's mean, shifted one step.
    mppi_seed:
        Seed of the planner's sampling.
    latent_dim:
        Dimension of the encoder latent ``z``.
    latent_tau:
        Polyak rate of the planner's target copies.
    imitator_q_weight:
        Weight of the value-distillation loss that shapes the goal space.
    goal_repr_scale, goal_repr_stats_momentum:
        Output bound of the goal-representation head and EMA rate of its
        normalisation statistics.
    """

    def __init__(
        self,
        obs_dim,
        act_dim,
        # High-level policy
        hidden_dims=(256, 256, 256),
        gamma=0.99,
        tau=0.005,
        lr=3e-4,
        high_buffer_size=300_000,
        low_buffer_size=1_000_000,
        alpha=1,
        alpha_lr=7e-3,
        auto_alpha=True,
        horizon=10,
        subgoal_dim=5,
        goal_dim=None,
        num_of_candidates=256,
        high_level_reward_scale=1,
        # Planner (iCEM)
        mppi_population_size=300,
        mppi_elite_size=10,
        mppi_num_iterations=3,
        mppi_alpha=0.1,
        mppi_init_var=(1.0, 0.25),
        mppi_colored_noise_beta=2.0,
        mppi_population_decay=1.25,
        mppi_keep_elites_fraction=0.3,
        mppi_add_mean_to_samples=True,
        mppi_seed=0,
        # Latent model
        latent_dim=512,
        latent_tau=0.005,
        imitator_q_weight=1e-4,
        goal_repr_scale=3.0,
        goal_repr_stats_momentum=0.001,
        # Off-policy correction
        relabel_noise_std=0.5,
        # Warm start
        mppi_warm_start_mean=True,
        mppi_shift_elites_fraction=0.3,
    ):
        # ------------------------------------------------------------------
        # Dimensions
        # ------------------------------------------------------------------
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        if goal_dim is None:
            goal_dim = self.obs_dim
        self.goal_dim = int(goal_dim)
        if self.goal_dim <= 0:
            raise ValueError("goal_dim must be positive")
        self.subgoal_dim = int(subgoal_dim)
        if self.subgoal_dim <= 0:
            raise ValueError("subgoal_dim must be positive")
        self.high_buffer_size = int(high_buffer_size)
        self._compute_subgoal_jit = None
        self._relabel_high_level_jit = None
        self.horizon = int(horizon)
        self.num_of_candidates = int(num_of_candidates)

        self.relabel_noise_std = float(relabel_noise_std)
        if self.relabel_noise_std <= 0.0:
            raise ValueError("relabel_noise_std must be positive")

        # ------------------------------------------------------------------
        # Latent model and high-level policy
        # ------------------------------------------------------------------
        self.latent_dim = int(latent_dim)
        self.latent_tau = float(latent_tau)
        self.imitator_q_weight = float(imitator_q_weight)
        self.goal_repr_scale = float(goal_repr_scale)
        self.goal_repr_stats_momentum = float(goal_repr_stats_momentum)
        self.latent_high = SAC_LATENT(
            obs_dim=self.obs_dim,
            low_level_act_dim=self.act_dim,
            subgoal_dim=self.subgoal_dim,
            hidden_dims=hidden_dims,
            gamma=gamma,
            tau=tau,
            delay_update=1,
            reward_scale=high_level_reward_scale,
            lr=lr,
            alpha_lr=alpha_lr,
            auto_alpha=auto_alpha,
            alpha=alpha,
            latent_dim=self.latent_dim,
            latent_tau=self.latent_tau,
            goal_dim=self.goal_dim,
            imitator_q_weight=self.imitator_q_weight,
            goal_repr_scale=self.goal_repr_scale,
            goal_repr_stats_momentum=self.goal_repr_stats_momentum,
        )

        # ------------------------------------------------------------------
        # Planner
        # ------------------------------------------------------------------
        self.mppi_population_size = mppi_population_size
        self.mppi_elite_size = mppi_elite_size
        self.mppi_num_iterations = mppi_num_iterations
        self.mppi_alpha = mppi_alpha
        self.mppi_colored_noise_beta = mppi_colored_noise_beta
        self.mppi_population_decay = mppi_population_decay
        self.mppi_keep_elites_fraction = mppi_keep_elites_fraction
        self.mppi_add_mean_to_samples = mppi_add_mean_to_samples
        self.mppi_shift_elites_fraction = mppi_shift_elites_fraction
        self._derive_mppi_settings()

        self.mppi_init_var_arr = self._action_vector(mppi_init_var, "mppi_init_var")

        self.mppi_seed = int(mppi_seed)
        self.low_buffer_size = int(low_buffer_size)
        # Action bounds, set from the environment by `_configure_action_bounds_from_env`.
        self._action_low = -np.ones(self.act_dim, dtype=np.float32)
        self._action_high = np.ones(self.act_dim, dtype=np.float32)

        self._mppi_key = None
        self._mppi_plan_jit = None

        # Segment tracking buffers (allocated in init_train_state)
        self._high_seg_start_obs = None
        self._high_seg_start_goal = None
        self._high_seg_reward_sum = None

        self.mppi_warm_start_mean = bool(mppi_warm_start_mean)
        self._carry = {}
        self._carry_mean = None
        self._carry_elites = None

    # -----------------------------------------------------------------------
    # Planner settings
    # -----------------------------------------------------------------------

    def _derive_mppi_settings(self):
        """Validate the planner settings and size the per-iteration populations."""
        self.mppi_population_size = int(self.mppi_population_size)
        self.mppi_elite_size = int(self.mppi_elite_size)
        if self.mppi_elite_size > self.mppi_population_size:
            raise ValueError(
                f"mppi_elite_size ({self.mppi_elite_size}) must be <= "
                f"mppi_population_size ({self.mppi_population_size})"
            )
        self.mppi_num_iterations = int(self.mppi_num_iterations)
        if self.mppi_num_iterations < 1:
            raise ValueError("mppi_num_iterations must be at least 1")
        self.mppi_alpha = float(self.mppi_alpha)

        self.mppi_colored_noise_beta = float(self.mppi_colored_noise_beta)
        if self.mppi_colored_noise_beta < 0.0:
            raise ValueError("mppi_colored_noise_beta must be non-negative")
        self.mppi_population_decay = float(self.mppi_population_decay)
        if self.mppi_population_decay < 1.0:
            raise ValueError("mppi_population_decay must be >= 1.0")
        self.mppi_keep_elites_fraction = float(self.mppi_keep_elites_fraction)
        if not 0.0 <= self.mppi_keep_elites_fraction <= 1.0:
            raise ValueError("mppi_keep_elites_fraction must lie in [0, 1]")
        self.mppi_add_mean_to_samples = bool(self.mppi_add_mean_to_samples)

        self.mppi_num_keep_elites = int(
            round(self.mppi_keep_elites_fraction * self.mppi_elite_size)
        )
        # Per-iteration population, floored at twice the elite-set size.
        decay_floor = min(2 * self.mppi_elite_size, self.mppi_population_size)
        self.mppi_population_sizes = tuple(
            max(
                int(round(self.mppi_population_size
                          * self.mppi_population_decay ** (-i))),
                decay_floor,
            )
            for i in range(self.mppi_num_iterations)
        )

        self.mppi_shift_elites_fraction = float(self.mppi_shift_elites_fraction)
        if not 0.0 <= self.mppi_shift_elites_fraction <= 1.0:
            raise ValueError("mppi_shift_elites_fraction must lie in [0, 1]")
        self.mppi_num_shift_elites = int(
            round(self.mppi_shift_elites_fraction * self.mppi_elite_size)
        )

    def _action_vector(self, value, name):
        """Return a scalar-or-vector setting with one entry per action."""
        vector = np.atleast_1d(np.asarray(value, dtype=np.float32))
        if vector.size == 1:
            vector = np.full(self.act_dim, vector.item(), dtype=np.float32)
        elif vector.shape != (self.act_dim,):
            raise ValueError(
                f"{name} must be scalar or length {self.act_dim}, "
                f"got shape {vector.shape}"
            )
        return np.asarray(vector, dtype=np.float32).copy()

    def _configure_action_bounds_from_env(self, env):
        """Plan in the action box of ``env`` (a single or a vector env)."""
        action_space = getattr(env, "single_action_space", env.action_space)
        low = self._action_vector(action_space.low, "environment action low")
        high = self._action_vector(action_space.high, "environment action high")
        if np.any(~np.isfinite(low)) or np.any(~np.isfinite(high)):
            raise ValueError("The planner requires finite environment action bounds")
        if np.any(low >= high):
            raise ValueError("Every action lower bound must be below its upper bound")
        if np.array_equal(low, self._action_low) and np.array_equal(
            high, self._action_high
        ):
            return
        self._action_low = low
        self._action_high = high
        # The compiled solver captures the bounds as constants, so rebuild it.
        self._init_mpc()

    # -----------------------------------------------------------------------
    # Train-state management
    # -----------------------------------------------------------------------

    def init_train_state(self, cfg):
        n = cfg.n_train_envs
        self._high_seg_start_obs = np.zeros((n, self.obs_dim + self.goal_dim), dtype=np.float32)
        self._high_seg_start_goal = np.zeros((n, self.subgoal_dim), dtype=np.float32)
        self._high_seg_reward_sum = np.zeros((n,), dtype=np.float32)

        self._init_mpc()
        state = self.latent_high.init_train_state(cfg)

        self._compute_subgoal_jit = jax.jit(
            self._compute_subgoal, static_argnames=("deterministic",)
        )
        return state

    # -----------------------------------------------------------------------
    # Buffer management
    # -----------------------------------------------------------------------

    def init_buffer(self, obs_dim, act_dim, cfg):
        self.low_buffer = ExperienceReplayBuffer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            size=self.low_buffer_size,
            seed=cfg.seed,
        )
        self.high_buffer = HighLevelReplayBuffer(
            high_obs_dim=obs_dim + self.goal_dim,
            subgoal_dim=self.subgoal_dim,
            size=self.high_buffer_size,
            seed=cfg.seed,
        )

    def load_buffer(self, path, resume_step):
        self.low_buffer = self.low_buffer.__class__.load(
            op.join(path, 'buffers', f'low_replay_buffer_{resume_step}.pkl'))
        self.high_buffer = self.high_buffer.__class__.load(
            op.join(path, 'buffers', f'high_replay_buffer_{resume_step}.pkl'))

    def save_buffer(self, path, step):
        self.low_buffer.save(
            op.join(path, 'buffers', f'low_replay_buffer_{step}.pkl'))
        self.high_buffer.save(
            op.join(path, 'buffers', f'high_replay_buffer_{step}.pkl'))

    # -----------------------------------------------------------------------
    # High-level policy helpers
    # -----------------------------------------------------------------------

    def _absolute_subgoal(self, goal_representation, high_action):
        """The subgoal a high-level displacement implies (unclipped)."""
        return goal_representation + high_action

    def _compute_subgoal(
        self,
        state,
        observation,
        desired_goal,
        subgoal,
        high_action,
        need_new_goal,
        key,
        deterministic=False,
    ):
        key, high_key = jax.random.split(key, 2)
        new_high_action = self.latent_high.get_action(
            state, observation,desired_goal, high_key, deterministic=deterministic
        )
        # The subgoal lives in the goal space of the planner's target copies.
        ema_state = state.replace(variables=state.ema_variables)
        current_goal_representation = self.latent_high.get_goal_representation(
            ema_state, observation
        )
        new_subgoal = self._absolute_subgoal(
            current_goal_representation, new_high_action
        )
        mask = need_new_goal[:, None]
        return (
            jnp.where(mask, new_subgoal, subgoal),
            jnp.where(mask, new_high_action, high_action),
        )

    # -----------------------------------------------------------------------
    # Latent encoding helpers
    # -----------------------------------------------------------------------

    def _encode(self, encoder_params, model_obs):
        return self.latent_high.encoder.apply(encoder_params, model_obs)

    def _goal_representation(self, goal_representation_params, z):
        return self.latent_high.goal_representation_model.apply(
            goal_representation_params, z
        )

    # -----------------------------------------------------------------------
    # Latent rollout and scoring
    # -----------------------------------------------------------------------

    def _rollout_latent(self, dynamics_params, z0, actions):
        """Roll an action sequence through the learned latent dynamics."""
        def step(z, u):
            z_next = self.latent_high.dynamics_model.apply(dynamics_params, z, u)
            return z_next, z_next

        _, z_traj = jax.lax.scan(step, z0, actions)
        return z_traj

    def _latent_trajectory_value(
        self,
        goal_representation_params,
        z_traj,
        subgoal,
        valid_len,
    ):
        """Minus the goal-space distance to the subgoal after ``valid_len`` steps."""
        horizon = z_traj.shape[0]
        represented_traj = self._goal_representation(
            goal_representation_params, z_traj
        )
        goal_value = -jnp.linalg.norm(
            represented_traj - subgoal[None, :], axis=-1
        )
        terminal_idx = jnp.clip(valid_len - 1, 0, horizon - 1)
        return jax.lax.dynamic_index_in_dim(
            goal_value, terminal_idx, axis=0, keepdims=False
        )

    # -----------------------------------------------------------------------
    # Population sampling
    # -----------------------------------------------------------------------

    def _colored_noise(self, key, population_size, horizon, act_dim, dtype):
        """Unit-variance noise of shape ``(population_size, horizon, act_dim)``,
        correlated along the horizon with PSD ``~ 1/f**beta``."""
        s_scale = self._noise_s_scale
        n_freq = s_scale.shape[0]
        real_key, imag_key = jax.random.split(key)
        shape = (population_size, act_dim, n_freq)
        real = jax.random.normal(real_key, shape, dtype=dtype) * s_scale
        imag = jax.random.normal(imag_key, shape, dtype=dtype) * s_scale
        root_two = float(np.sqrt(2.0))
        if horizon % 2 == 0:
            imag = imag.at[..., -1].set(0.0)
            real = real.at[..., -1].mul(root_two)
        imag = imag.at[..., 0].set(0.0)
        real = real.at[..., 0].mul(root_two)
        sequences = jnp.fft.irfft(
            real + 1j * imag, n=horizon, axis=-1
        ) / self._noise_sigma
        # (population, act_dim, horizon) -> (population, horizon, act_dim)
        return jnp.swapaxes(sequences, -1, -2).astype(dtype)

    def _sample_population(
        self,
        mean,
        var,
        key,
        *,
        population_size,
        u_low,
        u_high,
        colored,
    ):
        """Sample action sequences around ``mean`` and clip them to the action box."""
        horizon = mean.shape[0]
        act_dim = mean.shape[1]
        if colored:
            noise = self._colored_noise(
                key, population_size, horizon, act_dim, mean.dtype
            )
        else:
            noise = jax.random.normal(
                key,
                shape=(population_size, horizon, act_dim),
                dtype=mean.dtype,
            )
        scale = jnp.sqrt(var + 1e-12)
        return jnp.clip(noise * scale + mean, u_low, u_high)

    # -----------------------------------------------------------------------
    # iCEM solver (latent space)
    # -----------------------------------------------------------------------

    def _mppi_solve_one(
        self,
        encoder_params,
        dynamics_params,
        goal_representation_params,
        x0,
        subgoal,
        key,
        init_mean,
        init_var,
        valid_len,
        shifted_elites,
        *,
        population_sizes,
        elite_size,
        alpha,
        u_low,
        u_high,
        colored,
        num_keep_elites,
        add_mean_to_samples,
    ):
        """Latent-space iCEM for one environment.

        Returns ``(plan, mean, elites)``: the best sequence scored, the fitted mean and
        the final elite set. ``shifted_elites`` (or ``None``) joins the first population.
        """
        z0 = self._encode(encoder_params, x0)

        def score(population):
            def value_one(actions):
                z_traj = self._rollout_latent(dynamics_params, z0, actions)
                return self._latent_trajectory_value(
                    goal_representation_params,
                    z_traj,
                    subgoal,
                    valid_len,
                )

            values = jax.vmap(value_one)(population)
            return jnp.where(jnp.isnan(values), -1e10, values)

        num_iterations = len(population_sizes)
        mean, var = init_mean, init_var
        best_plan = init_mean
        best_value = jnp.asarray(-jnp.inf, dtype=init_mean.dtype)
        kept_elites = None
        elites = None

        for iteration, population_size in enumerate(population_sizes):
            key, population_key = jax.random.split(key)
            population = self._sample_population(
                mean,
                var,
                population_key,
                population_size=population_size,
                u_low=u_low,
                u_high=u_high,
                colored=colored,
            )

            extra = []
            if iteration == 0:
                if shifted_elites is not None:
                    extra.append(shifted_elites)
            elif kept_elites is not None:
                extra.append(kept_elites)
            if add_mean_to_samples and iteration == num_iterations - 1:
                extra.append(jnp.clip(mean, u_low, u_high)[None])
            if extra:
                population = jnp.concatenate([population] + extra, axis=0)

            values = score(population)
            # top_k sorts descending, so index 0 is the best of this iteration.
            elite_values, elite_idx = jax.lax.top_k(values, elite_size)
            elites = population[elite_idx]

            new_mean = elites.mean(axis=0)
            new_var = elites.var(axis=0)
            mean = alpha * mean + (1.0 - alpha) * new_mean
            var = alpha * var + (1.0 - alpha) * new_var

            improved = elite_values[0] > best_value
            best_plan = jnp.where(improved, elites[0], best_plan)
            best_value = jnp.maximum(best_value, elite_values[0])

            if num_keep_elites > 0 and iteration < num_iterations - 1:
                kept_elites = elites[:num_keep_elites]

        return jnp.clip(best_plan, u_low, u_high), mean, elites

    def _mppi_solve_batched(
        self,
        encoder_params,
        dynamics_params,
        goal_representation_params,
        mpc_state,
        subgoal,
        key,
        init_mean,
        init_var,
        valid_len,
        shifted_elites,
        **solver_kwargs,
    ):
        """Batched latent iCEM: one independent solve per environment."""
        keys = jax.random.split(key, mpc_state.shape[0])

        def per_env(x0, goal, env_key, mean, var, env_valid_len, env_elites):
            return self._mppi_solve_one(
                encoder_params,
                dynamics_params,
                goal_representation_params,
                x0,
                goal,
                env_key,
                mean,
                var,
                env_valid_len,
                env_elites,
                **solver_kwargs,
            )

        if shifted_elites is None:
            return jax.vmap(
                lambda x0, goal, env_key, mean, var, env_valid_len: per_env(
                    x0, goal, env_key, mean, var, env_valid_len, None
                )
            )(mpc_state, subgoal, keys, init_mean, init_var, valid_len)
        return jax.vmap(per_env)(
            mpc_state, subgoal, keys, init_mean, init_var, valid_len,
            shifted_elites,
        )

    # -----------------------------------------------------------------------
    # Planner initialisation
    # -----------------------------------------------------------------------

    def _reset_planner_state(self):
        """Restart the planner's random streams and drop its warm start."""
        self._mppi_key = jax.random.PRNGKey(self.mppi_seed)
        self._mppi_np_rng = np.random.default_rng(self.mppi_seed)
        self._carry = {}
        self._carry_mean = None
        self._carry_elites = None

    def _init_mpc(self):
        u_low = jnp.asarray(self._action_low, dtype=jnp.float32)
        u_high = jnp.asarray(self._action_high, dtype=jnp.float32)

        self._colored = self.mppi_colored_noise_beta > 0.0
        s_scale, sigma = _colored_noise_spectrum(
            int(self.horizon), self.mppi_colored_noise_beta
        )
        self._noise_s_scale = jnp.asarray(s_scale, dtype=jnp.float32)
        self._noise_sigma = float(sigma)

        self._mppi_plan_jit = jax.jit(
            partial(
                self._mppi_solve_batched,
                population_sizes=self.mppi_population_sizes,
                elite_size=int(self.mppi_elite_size),
                alpha=float(self.mppi_alpha),
                u_low=u_low,
                u_high=u_high,
                colored=self._colored,
                num_keep_elites=int(self.mppi_num_keep_elites),
                add_mean_to_samples=self.mppi_add_mean_to_samples,
            )
        )
        self._reset_planner_state()

    # -----------------------------------------------------------------------
    # Warm start
    # -----------------------------------------------------------------------

    def _ensure_carry_storage(self, n_envs):
        """Select the warm start kept for ``n_envs`` environments."""
        carry = self._carry.get(n_envs)
        if carry is None:
            carry = [
                np.zeros((n_envs, self.horizon, self.act_dim), dtype=np.float32),
                np.zeros(
                    (n_envs, self.mppi_num_shift_elites, self.horizon, self.act_dim),
                    dtype=np.float32,
                ),
            ]
            self._carry[n_envs] = carry
        self._carry_mean, self._carry_elites = carry

    def _reset_carry_at_segment_start(self, segment_start):
        if np.any(segment_start):
            self._carry_mean[segment_start] = 0.0
            self._carry_elites[segment_start] = 0.0

    def _reset_unscored_tail(self, mean, valid_len):
        """Zero the mean past the segment boundary."""
        tail_mask = (
            np.arange(self.horizon)[None, :]
            >= np.asarray(valid_len, dtype=np.int32)[:, None]
        )
        if not np.any(tail_mask):
            return mean
        mean = mean.copy()
        mean[tail_mask] = 0.0
        return mean

    @staticmethod
    def _shift_mean(mean):
        """Advance the mean one step, padding the end with zeros."""
        shifted = np.zeros_like(mean)
        shifted[..., :-1, :] = mean[..., 1:, :]
        return shifted

    def _shift_elites(self, elites):
        """Advance kept elites one step and end each with a uniform random action."""
        shifted = np.empty_like(elites)
        shifted[..., :-1, :] = elites[..., 1:, :]
        shifted[..., -1, :] = self._mppi_np_rng.uniform(
            low=self._action_low,
            high=self._action_high,
            size=elites.shape[:-2] + (self.act_dim,),
        )
        return shifted

    # -----------------------------------------------------------------------
    # Acting
    # -----------------------------------------------------------------------

    def _batch_mpc_actions(
        self, latent_model_state, mpc_state, subgoal, t_in_segment
    ):
        """Solve each step, execute the first action, and shift the warm start."""
        mpc_state = np.asarray(mpc_state, dtype=np.float32)
        subgoal = np.asarray(subgoal, dtype=np.float32)
        t_in_segment = np.asarray(t_in_segment, dtype=np.int32)
        n_envs = mpc_state.shape[0]
        self._ensure_carry_storage(n_envs)
        self._reset_carry_at_segment_start(t_in_segment == 0)

        if self.mppi_warm_start_mean:
            init_mean = self._carry_mean.copy()
        else:
            init_mean = np.zeros(
                (n_envs, self.horizon, self.act_dim), dtype=np.float32
            )
        init_var = np.broadcast_to(
            self.mppi_init_var_arr, (n_envs, self.horizon, self.act_dim)
        ).copy()

        # Plan only the steps left in the segment.
        valid_len = np.clip(
            self.horizon - t_in_segment, 1, self.horizon
        ).astype(np.int32)
        init_mean = self._reset_unscored_tail(init_mean, valid_len)

        shifted_elites = (
            jnp.asarray(self._carry_elites)
            if self.mppi_num_shift_elites > 0
            else None
        )

        self._mppi_key, solve_key = jax.random.split(self._mppi_key)
        plan, new_mean, new_elites = self._mppi_plan_jit(
            latent_model_state.ema_variables["encoder"],
            latent_model_state.ema_variables["dynamics_model"],
            latent_model_state.ema_variables["goal_representation_model"],
            jnp.asarray(mpc_state),
            jnp.asarray(subgoal),
            solve_key,
            jnp.asarray(init_mean),
            jnp.asarray(init_var),
            jnp.asarray(valid_len),
            shifted_elites,
        )
        plan, new_mean = jax.device_get((plan, new_mean))
        self._carry_mean = self._shift_mean(np.asarray(new_mean, dtype=np.float32))
        if self.mppi_num_shift_elites > 0:
            kept = jax.device_get(new_elites[:, : self.mppi_num_shift_elites])
            self._carry_elites = self._shift_elites(np.asarray(kept, dtype=np.float32))
        self._carry[n_envs] = [self._carry_mean, self._carry_elites]
        return np.asarray(plan, dtype=np.float32)[:, 0, :]

    def get_action(
        self,
        state,
        obs,
        key,
        deterministic=False,
        subgoal=None,
        high_action=None,
        t_in_segment=None,
    ):
        """Rollout policy: learned subgoals reached by latent-space iCEM."""
        mpc_state = np.asarray(obs['observation'])
        n_envs = mpc_state.shape[0]
        if t_in_segment is None:
            t_in_segment_np = np.zeros(n_envs, dtype=np.int32)
        else:
            t_in_segment_np = np.asarray(t_in_segment, dtype=np.int32)

        if subgoal is None:
            need_new_goal_np = np.ones((n_envs,), dtype=bool)
            subgoal = jnp.zeros((n_envs, self.subgoal_dim), dtype=jnp.float32)
        else:
            need_new_goal_np = t_in_segment_np == 0
        if high_action is None:
            high_action = jnp.zeros(
                (n_envs, self.subgoal_dim), dtype=jnp.float32
            )

        if not np.any(need_new_goal_np):
            subgoal_for_step = np.asarray(subgoal, dtype=np.float32)
            high_action_for_step = np.asarray(high_action, dtype=np.float32)
        else:
            observation = jnp.asarray(obs['observation'])
            desired_goal = jnp.asarray(obs['desired_goal'])
            subgoal = jnp.asarray(subgoal)
            high_action = jnp.asarray(high_action)
            need_new_goal = jnp.asarray(need_new_goal_np)
            subgoal_for_step, high_action_for_step = self._compute_subgoal_jit(
                state,
                observation,
                desired_goal,
                subgoal,
                high_action,
                need_new_goal,
                key,
                deterministic=deterministic,
            )
            subgoal_for_step, high_action_for_step = jax.device_get(
                (subgoal_for_step, high_action_for_step)
            )

        low_action = self._batch_mpc_actions(
            state,
            mpc_state,
            subgoal_for_step,
            t_in_segment_np,
        )
        return low_action, {
            't_in_segment': t_in_segment_np,
            'subgoal': subgoal_for_step,
            'high_action': high_action_for_step,
        }

    # -----------------------------------------------------------------------
    # Env interaction
    # -----------------------------------------------------------------------

    @staticmethod
    def _env_debug_metrics(info: dict) -> dict:
        """The ``debug/...`` entries of a vector env's info dict."""
        return {
            key: np.asarray(value, dtype=np.float64)
            for key, value in info.items()
            if key.startswith("debug/")
        }

    def warmup(self, cfg, env):
        """Fill the buffers with uniformly random actions and displacements.

        Returns the number of environment steps taken.
        """
        self._configure_action_bounds_from_env(env)
        self._reset_planner_state()
        obs, _ = env.reset()
        observation = obs['observation']
        desired_goal = obs['desired_goal']
        sg_dim = int(self.subgoal_dim)
        n_envs = int(cfg.n_train_envs)

        # Displacements in the [-1, 1] range of the SAC actor.
        low = -np.ones((1, sg_dim), dtype=np.float32)
        high = np.ones((1, sg_dim), dtype=np.float32)
        high_action = (
            (high - low) * np.random.rand(n_envs, sg_dim) + low
        ).astype(np.float32)
        self._high_seg_reward_sum.fill(0.0)
        step = 0

        while step < cfg.warmup_steps:
            current_t = (elapsed_steps(env) % self.horizon).astype(np.int32)

            start_mask = current_t == 0
            if np.any(start_mask):
                n_start = int(start_mask.sum())
                high_action[start_mask] = (
                    (high - low) * np.random.rand(n_start, sg_dim) + low
                ).astype(np.float32)
                self._high_seg_start_goal[start_mask] = high_action[start_mask]
                self._high_seg_start_obs[start_mask] = np.concatenate(
                    [observation[start_mask], desired_goal[start_mask]], axis=-1
                )
                self._high_seg_reward_sum[start_mask] = 0.0

            action = np.random.uniform(
                low=np.asarray(env.action_space.low, dtype=np.float32),
                high=np.asarray(env.action_space.high, dtype=np.float32),
                size=env.action_space.shape,
            ).astype(np.float32)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_observation = next_obs['observation']

            self.low_buffer.add_batch(Experience(observation, action, next_observation))
            self._high_seg_reward_sum += reward.astype(np.float32)

            dones = terminated | truncated
            push_mask = (current_t == self.horizon - 1) | dones
            if np.any(push_mask):
                idx = np.where(push_mask)[0]
                high_exp = HighLevelExperience(
                    start_obs=self._high_seg_start_obs[idx],
                    start_goal=self._high_seg_start_goal[idx],
                    reward=self._high_seg_reward_sum[idx],
                    done=terminated[idx],
                    final_obs=np.concatenate(
                        [next_observation[idx], desired_goal[idx]], axis=-1
                    ),
                )
                self.high_buffer.add_batch(high_exp)

            if dones.any():
                next_obs, _ = env.reset(options={'reset_mask': dones})
            observation = next_obs['observation']
            desired_goal = next_obs['desired_goal']
            step += cfg.n_train_envs

        return step

    def sample(
        self, cfg, env, policy_fn, state,
        obs: np.ndarray, sample_key: jax.Array, policy_aux: dict
    ):
        self._configure_action_bounds_from_env(env)
        current_t = (elapsed_steps(env) % self.horizon).astype(np.int32)

        sample_key, r1 = jax.random.split(sample_key, 2)
        policy_aux = {**policy_aux, 't_in_segment': current_t}
        action = policy_fn(state, obs, r1, **policy_aux)
        action, policy_aux = action if isinstance(action, tuple) else (action, {})
        action = jax.device_get(action).astype(np.float32)

        high_action = policy_aux['high_action']
        desired_goal = obs['desired_goal']
        observation = obs['observation']

        start_mask = current_t == 0
        if np.any(start_mask):
            self._high_seg_start_obs[start_mask] = np.concatenate(
                [observation[start_mask], desired_goal[start_mask]], axis=-1
            )
            self._high_seg_start_goal[start_mask] = high_action[start_mask]
            self._high_seg_reward_sum[start_mask] = 0.0

        next_obs, reward, terminated, truncated, info = env.step(action)
        next_observation = next_obs['observation']

        self.low_buffer.add_batch(Experience(observation, action, next_observation))
        self._high_seg_reward_sum += reward.astype(np.float32)
        dones = terminated | truncated

        push_mask = (current_t == self.horizon - 1) | dones
        if np.any(push_mask):
            idx = np.where(push_mask)[0]
            high_exp = HighLevelExperience(
                start_obs=self._high_seg_start_obs[idx],
                start_goal=self._high_seg_start_goal[idx],
                reward=self._high_seg_reward_sum[idx],
                done=terminated[idx],
                final_obs=np.concatenate(
                    [next_observation[idx], desired_goal[idx]], axis=-1
                ),
            )
            self.high_buffer.add_batch(high_exp)

        if dones.any():
            next_obs, _ = env.reset(options={'reset_mask': dones})

        return next_obs, policy_aux, {
            'ep_returns': reward,
            'dones': dones,
            **self._env_debug_metrics(info),
        }

    # -----------------------------------------------------------------------
    # Learning
    # -----------------------------------------------------------------------

    def update(
        self,
        state,
        low_level_experience,
        high_level_experience,
        key,
        step,
    ) -> Tuple[TrainState, dict]:
        key, latent_update_key, _ = jax.random.split(key, 3)

        new_state, latent_high_info = self.latent_high.update(
            state,
            low_level_experience,
            high_level_experience,
            latent_update_key,
            step,
        )

        info = {}
        for k, v in latent_high_info.items():
            if k.startswith("debug/"):
                info[k] = v
            elif f"debug/{k}" not in latent_high_info:
                info[f"latent_high_model/{k}"] = v
        return new_state, info

    def update_logic(self, cfg, update_fn, state, key, step):
        key, relabel_key, update_key = jax.random.split(key, 3)
        low_experience = self.low_buffer.sample(cfg.batch_size)
        high_experience = self.high_buffer.sample(cfg.batch_size)
        high_experience = self.relabel_high_level_experience(state, high_experience, relabel_key)

        state, _update_metrics = update_fn(
            state, low_experience, high_experience, update_key, jnp.int32(step)
        )
        return state, _update_metrics

    # -----------------------------------------------------------------------
    # Off-policy correction (goal relabeling)
    # -----------------------------------------------------------------------

    def relabel_high_level_experience(self, state, high_level_experience, key):
        """Relabel the ``start_goal`` of sampled high-level segments.

        The candidates are the stored displacement and ``num_of_candidates`` Gaussian
        perturbations of it (std ``relabel_noise_std``, clipped to ``[-1, 1]``). The
        candidate whose subgoal is closest, in the target copies' goal space, to the
        segment's final state is kept.
        """
        if self._relabel_high_level_jit is None:
            self._relabel_high_level_jit = jax.jit(self._relabel_high_level_experience)
        corrected_start_goal = self._relabel_high_level_jit(
            state.ema_variables['encoder'],
            state.ema_variables['goal_representation_model'],
            jnp.asarray(high_level_experience.start_obs),
            jnp.asarray(high_level_experience.start_goal),
            jnp.asarray(high_level_experience.final_obs),
            key,
        )
        return high_level_experience._replace(start_goal=corrected_start_goal)

    def _relabel_high_level_experience(
        self,
        encoder_params,
        goal_representation_params,
        start_obs,
        start_goal,
        final_obs,
        key,
    ):
        def goal_repr(raw_obs):
            model_obs = raw_obs[..., : self.obs_dim]
            z = self.latent_high.encoder.apply(encoder_params, model_obs)
            return self.latent_high.goal_representation_model.apply(
                goal_representation_params, z
            )

        obs_only = start_obs[..., : self.obs_dim]
        final_state = final_obs[..., : self.obs_dim]

        f0_now = goal_repr(obs_only)          # [B, g]
        f_final_now = goal_repr(final_state)  # [B, g]

        b, g = start_goal.shape
        key, noise_key = jax.random.split(key)
        noise = jax.random.normal(noise_key, (b, self.num_of_candidates, g))
        random_disp = start_goal[:, None, :] + self.relabel_noise_std * noise
        random_disp = jnp.clip(random_disp, -1.0, 1.0)

        candidates = jnp.concatenate(
            [start_goal[:, None, :], random_disp], axis=1
        )  # [B, C, g] -- C = 1 + num_of_candidates

        g_abs = self._absolute_subgoal(f0_now[:, None, :], candidates)        # [B, C, g]
        dist = jnp.linalg.norm(f_final_now[:, None, :] - g_abs, axis=-1)     # [B, C]

        best_idx = jnp.argmin(dist, axis=1)  # [B]
        corrected_goal = jnp.take_along_axis(
            candidates, best_idx[:, None, None], axis=1
        )[:, 0, :]
        return corrected_goal
