"""VALP: a SAC high level over a learned goal space, and an iCEM planner as the low level.

* **High level**: SAC over ``[observation, desired_goal]`` emits a displacement in the
  learned goal space; the subgoal is the current goal representation plus that
  displacement.
* **Low level**: iCEM (Pinneri et al., 2021) plans action sequences through the learned
  latent dynamics, minimising the distance between the final predicted state's goal
  representation and the subgoal. It re-plans at every environment step and executes
  the first action. It plans against slowly updated copies of the encoder, dynamics
  model and goal representation.
* **Off-policy correction**: sampled high-level segments have their displacement
  relabeled, HIRO-style, from the stored one and Gaussian perturbations of it.
"""

import logging
import os.path as op
from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .latent_sac import SAC_LATENT
from .latent_sac_transfer import SAC_LATENT_TRANSFER
from .common import Algorithm, TrainState
from hrl.utils import Experience, HighLevelExperience
from hrl.utils.buffer import HighLevelReplayBuffer, ExperienceReplayBuffer
from hrl.utils.vec_env import elapsed_steps

logger = logging.getLogger(__name__)


def _colored_noise_spectrum(horizon, beta):
    """Per-frequency amplitudes and normaliser for unit-variance noise with PSD ~ 1/f^beta.

    Returns ``(s_scale, sigma)``: ``s_scale`` scales the ``horizon//2 + 1`` rfft bins and
    ``sigma`` renormalises the inverse transform.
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


class VALP(Algorithm):
    """VALP.

    Parameters
    ----------
    obs_dim, act_dim:
        Environment observation and action dimensions.
    hidden_dims:
        Hidden layer sizes of the high-level actor and critic, the encoder, the
        goal-representation head and the imitator Q.
    gamma, tau, lr, alpha, alpha_lr, auto_alpha:
        SAC hyper-parameters of the high level.
    high_buffer_size, low_buffer_size:
        Replay buffer capacities.
    high_level_reward_scale:
        Scale of the summed segment reward in the high-level TD target.
    horizon:
        Segment length: environment steps per subgoal.
    subgoal_dim:
        Dimension of the learned goal space.
    goal_dim:
        Desired-goal dimension; inferred from ``env_name`` when omitted (3 on AntFall,
        2 otherwise).
    num_of_candidates, relabel_noise_std:
        Number and std of the Gaussian candidates of the off-policy correction.
    mppi_population_size, mppi_num_iterations, mppi_elite_size, mppi_alpha,
    mppi_init_var, mppi_colored_noise_beta, mppi_population_decay,
    mppi_keep_elites_fraction, mppi_shift_elites_fraction:
        iCEM settings: population size, iterations per step, elite-set size, momentum,
        initial action variance, colored-noise exponent, population decay, and the
        fractions of elites kept between iterations and carried to the next step.
    mppi_seed:
        Seed of the planner's sampling.
    latent_dim:
        Dimension of the encoder's latent.
    latent_tau:
        Polyak rate of the planner's copies of the encoder, dynamics model and goal
        representation.
    imitator_q_weight:
        Weight of the imitator-Q loss.
    goal_repr_scale, goal_repr_stats_momentum:
        Output bound of the goal representation and the momentum of its running
        normalisation statistics.
    transfer, transfer_checkpoint_path, transfer_checkpoint_step:
        Goal-representation transfer: load the run at ``transfer_checkpoint_path`` (its
        latest step when ``transfer_checkpoint_step`` is None) and train only the
        high-level critic, actor and temperature.
    """

    def __init__(
        self,
        obs_dim,
        act_dim,
        hidden_dims=None,
        gamma=0.99,
        tau=0.005,
        lr=3e-4,
        high_buffer_size=300000,
        low_buffer_size=1_000_000,
        alpha=1,
        alpha_lr=7e-3,
        auto_alpha=True,
        horizon=10,
        subgoal_dim=30,
        goal_dim=None,
        num_of_candidates=256,
        high_level_reward_scale=1,
        env_name=None,
        mppi_population_size=300,
        mppi_elite_size=10,
        mppi_num_iterations=3,
        mppi_alpha=0.1,
        mppi_init_var=0.25,
        mppi_colored_noise_beta=2.0,
        mppi_population_decay=1.25,
        mppi_keep_elites_fraction=0.3,
        mppi_shift_elites_fraction=0.3,
        mppi_seed=0,
        latent_dim=512,
        latent_tau=0.005,
        imitator_q_weight=0.0001,
        goal_repr_scale=3.0,
        goal_repr_stats_momentum=0.001,
        relabel_noise_std=0.5,
        transfer=False,
        transfer_checkpoint_path=None,
        transfer_checkpoint_step=None,
    ):
        if hidden_dims is None:
            hidden_dims = [256, 256, 256]

        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        if goal_dim is None:
            goal_dim = 3 if "fall" in str(env_name).lower() else 2
        self.goal_dim = int(goal_dim)
        self.subgoal_dim = int(subgoal_dim)
        self.high_buffer_size = int(high_buffer_size)
        self.low_buffer_size = int(low_buffer_size)
        self.horizon = int(horizon)
        self.num_of_candidates = int(num_of_candidates)
        self.relabel_noise_std = float(relabel_noise_std)
        self._compute_subgoal_jit = None
        self._relabel_high_level_jit = None

        self.transfer = bool(transfer)
        if self.transfer:
            high_level_cls = SAC_LATENT_TRANSFER
            transfer_kwargs = dict(
                transfer_checkpoint_path=transfer_checkpoint_path,
                transfer_checkpoint_step=transfer_checkpoint_step,
            )
        else:
            high_level_cls = SAC_LATENT
            transfer_kwargs = {}
            if transfer_checkpoint_path or transfer_checkpoint_step:
                logger.warning("VALP: transfer=False, so transfer_checkpoint_path and "
                               "transfer_checkpoint_step are ignored.")

        self.latent_high = high_level_cls(
            **transfer_kwargs,
            obs_dim=self.obs_dim,
            low_level_act_dim=self.act_dim,
            subgoal_dim=self.subgoal_dim,
            hidden_dims=hidden_dims,
            gamma=gamma,
            tau=tau,
            reward_scale=high_level_reward_scale,
            lr=lr,
            alpha_lr=alpha_lr,
            auto_alpha=auto_alpha,
            alpha=alpha,
            latent_dim=int(latent_dim),
            latent_tau=float(latent_tau),
            goal_dim=self.goal_dim,
            imitator_q_weight=float(imitator_q_weight),
            goal_repr_scale=float(goal_repr_scale),
            goal_repr_stats_momentum=float(goal_repr_stats_momentum),
        )

        # Planner settings.
        self.mppi_population_size = int(mppi_population_size)
        self.mppi_elite_size = int(mppi_elite_size)
        self.mppi_num_iterations = int(mppi_num_iterations)
        self.mppi_alpha = float(mppi_alpha)
        self.mppi_colored_noise_beta = float(mppi_colored_noise_beta)
        self.mppi_population_decay = float(mppi_population_decay)
        self.mppi_num_keep_elites = int(round(float(mppi_keep_elites_fraction)
                                              * self.mppi_elite_size))
        self.mppi_num_shift_elites = int(round(float(mppi_shift_elites_fraction)
                                               * self.mppi_elite_size))
        decay_floor = min(2 * self.mppi_elite_size, self.mppi_population_size)
        self.mppi_population_sizes = tuple(
            max(int(round(self.mppi_population_size
                          * self.mppi_population_decay ** (-i))), decay_floor)
            for i in range(self.mppi_num_iterations)
        )
        init_var = np.atleast_1d(np.asarray(mppi_init_var, dtype=np.float32))
        self.mppi_init_var_arr = np.broadcast_to(init_var, (self.act_dim,)).copy()
        self.mppi_seed = int(mppi_seed)
        self._action_low = -np.ones(self.act_dim, dtype=np.float32)
        self._action_high = np.ones(self.act_dim, dtype=np.float32)

        self._mppi_key = None
        self._mppi_plan_jit = None
        self._carry = {}
        self._carry_mean = None
        self._carry_elites = None

        # Per-env segment buffers, allocated in init_train_state.
        self._high_seg_state_arr = None
        self._high_seg_action_arr = None
        self._high_seg_start_obs = None
        self._high_seg_start_goal = None
        self._high_seg_reward_sum = None
        self._env_idx = None

    # -----------------------------------------------------------------------
    # Train state and buffers
    # -----------------------------------------------------------------------

    def init_train_state(self, cfg):
        n = cfg.n_train_envs
        self._high_seg_state_arr = np.zeros((n, self.horizon, self.obs_dim), dtype=np.float32)
        self._high_seg_action_arr = np.zeros((n, self.horizon, self.act_dim), dtype=np.float32)
        self._high_seg_start_obs = np.zeros((n, self.obs_dim + self.goal_dim), dtype=np.float32)
        self._high_seg_start_goal = np.zeros((n, self.subgoal_dim), dtype=np.float32)
        self._high_seg_reward_sum = np.zeros((n,), dtype=np.float32)
        self._env_idx = np.arange(n)

        self._init_mpc()
        state = self.latent_high.init_train_state(cfg)
        # Warm-up's random displacements are anchored with the initial state.
        self._warmup_latent_high_state = state

        self._compute_subgoal_jit = jax.jit(
            self._compute_subgoal, static_argnames=("deterministic",)
        )
        return state

    def init_buffer(self, obs_dim, act_dim, cfg):
        # A low-level transition stores the subgoal it was collected under as its
        # desired_goal.
        self.low_buffer = ExperienceReplayBuffer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            size=self.low_buffer_size,
            seed=cfg.seed,
            desired_goal_dim=self.subgoal_dim,
        )
        self.high_buffer = HighLevelReplayBuffer(
            obs_dim=obs_dim,
            subgoal_dim=self.subgoal_dim,
            low_action_dim=act_dim,
            freq=self.horizon,
            size=self.high_buffer_size,
            seed=cfg.seed,
            high_obs_dim=obs_dim + self.goal_dim,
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
    # High level
    # -----------------------------------------------------------------------

    def _absolute_subgoal(self, goal_representation, high_action):
        """The subgoal a displacement implies: current goal representation + displacement."""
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
            state, observation, desired_goal, high_key, deterministic=deterministic
        )
        # Anchored in the planner's copy of the goal representation.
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

    def _make_low_experience(self, observation, action, terminated, next_observation,
                             subgoal):
        subgoal = np.asarray(subgoal, dtype=np.float32)
        zero_reward = np.zeros(observation.shape[0], dtype=np.float32)
        return Experience.create(
            observation, action, zero_reward, terminated, next_observation, subgoal
        )

    # -----------------------------------------------------------------------
    # Planner
    # -----------------------------------------------------------------------

    def _rollout_latent(self, dynamics_params, z0, actions):
        def step(z, u):
            z_next = self.latent_high.dynamics_model.apply(dynamics_params, z, u)
            return z_next, z_next

        _, z_traj = jax.lax.scan(step, z0, actions)
        return z_traj

    def _latent_trajectory_value(self, goal_representation_params, z_traj, subgoal,
                                 valid_len):
        """Negative distance to the subgoal at the last of the ``valid_len`` steps."""
        horizon = z_traj.shape[0]
        represented_traj = self.latent_high.goal_representation_model.apply(
            goal_representation_params, z_traj
        )
        goal_value = -jnp.linalg.norm(represented_traj - subgoal[None, :], axis=-1)
        terminal_idx = jnp.clip(valid_len - 1, 0, horizon - 1)
        return jax.lax.dynamic_index_in_dim(
            goal_value, terminal_idx, axis=0, keepdims=False
        )

    def _colored_noise(self, key, population_size, horizon, act_dim, dtype):
        """Unit-variance noise with PSD ~ 1/f^beta along the horizon."""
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
        return jnp.swapaxes(sequences, -1, -2).astype(dtype)

    def _sample_population(self, mean, var, key, *, population_size, u_low, u_high):
        horizon, act_dim = mean.shape
        noise = self._colored_noise(key, population_size, horizon, act_dim, mean.dtype)
        scale = jnp.sqrt(var + 1e-12)
        return jnp.clip(noise * scale + mean, u_low, u_high)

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
        num_keep_elites,
    ):
        """iCEM for one environment. Returns ``(plan, mean, elites)``."""
        z0 = self.latent_high.encoder.apply(encoder_params, x0)

        def score(population):
            def value_one(actions):
                z_traj = self._rollout_latent(dynamics_params, z0, actions)
                return self._latent_trajectory_value(
                    goal_representation_params, z_traj, subgoal, valid_len)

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
                mean, var, population_key,
                population_size=population_size, u_low=u_low, u_high=u_high,
            )
            extra = []
            if iteration == 0:
                if shifted_elites is not None:
                    extra.append(shifted_elites)
            elif kept_elites is not None:
                extra.append(kept_elites)
            if iteration == num_iterations - 1:
                extra.append(jnp.clip(mean, u_low, u_high)[None])
            population = jnp.concatenate([population] + extra, axis=0)

            values = score(population)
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
        """One independent iCEM solve per environment."""
        keys = jax.random.split(key, mpc_state.shape[0])

        def per_env(x0, goal, env_key, mean, var, env_valid_len, env_elites):
            return self._mppi_solve_one(
                encoder_params, dynamics_params, goal_representation_params,
                x0, goal, env_key, mean, var, env_valid_len, env_elites,
                **solver_kwargs,
            )

        if shifted_elites is None:
            return jax.vmap(
                lambda x0, goal, env_key, mean, var, env_valid_len: per_env(
                    x0, goal, env_key, mean, var, env_valid_len, None
                )
            )(mpc_state, subgoal, keys, init_mean, init_var, valid_len)
        return jax.vmap(per_env)(
            mpc_state, subgoal, keys, init_mean, init_var, valid_len, shifted_elites,
        )

    def _init_mpc(self):
        self._mppi_key = jax.random.PRNGKey(self.mppi_seed)
        u_low = jnp.asarray(self._action_low, dtype=jnp.float32)
        u_high = jnp.asarray(self._action_high, dtype=jnp.float32)
        s_scale, sigma = _colored_noise_spectrum(
            int(self.horizon), self.mppi_colored_noise_beta
        )
        self._noise_s_scale = jnp.asarray(s_scale, dtype=jnp.float32)
        self._noise_sigma = float(sigma)
        # Draws the fresh last action of the carried elites.
        self._mppi_np_rng = np.random.default_rng(self.mppi_seed)

        self._mppi_plan_jit = jax.jit(
            partial(
                self._mppi_solve_batched,
                population_sizes=self.mppi_population_sizes,
                elite_size=int(self.mppi_elite_size),
                alpha=float(self.mppi_alpha),
                u_low=u_low,
                u_high=u_high,
                num_keep_elites=int(self.mppi_num_keep_elites),
            )
        )
        self._carry = {}
        self._carry_mean = None
        self._carry_elites = None

    def _ensure_carry_storage(self, n_envs):
        carry = self._carry.get(n_envs)
        if carry is None:
            carry = [
                np.zeros((n_envs, self.horizon, self.act_dim), dtype=np.float32),
                np.zeros((n_envs, self.mppi_num_shift_elites, self.horizon, self.act_dim),
                         dtype=np.float32),
            ]
            self._carry[n_envs] = carry
        self._carry_mean, self._carry_elites = carry

    def _reset_carry_at_segment_start(self, segment_start):
        if np.any(segment_start):
            self._carry_mean[segment_start] = 0.0
            self._carry_elites[segment_start] = 0.0

    def _shift_carry_mean(self, mean):
        """Drop the executed step and repeat the last one."""
        shifted = np.empty_like(mean)
        shifted[..., :-1, :] = mean[..., 1:, :]
        shifted[..., -1, :] = mean[..., -1, :]
        return shifted

    def _shift_carry_elites(self, elites):
        """Drop the executed step and append a uniformly random action."""
        shifted = np.empty_like(elites)
        shifted[..., :-1, :] = elites[..., 1:, :]
        shifted[..., -1, :] = self._mppi_np_rng.uniform(
            low=self._action_low,
            high=self._action_high,
            size=elites.shape[:-2] + (self.act_dim,),
        )
        return shifted

    def _batch_mpc_actions(self, latent_model_state, mpc_state, subgoal, t_in_segment):
        """Plan for every env and return the first action of each plan."""
        mpc_state = np.asarray(mpc_state, dtype=np.float32)
        subgoal = np.asarray(subgoal, dtype=np.float32)
        t_in_segment = np.asarray(t_in_segment, dtype=np.int32)
        n_envs = mpc_state.shape[0]
        self._ensure_carry_storage(n_envs)
        self._reset_carry_at_segment_start(t_in_segment == 0)

        # Plan only the steps left in the segment.
        valid_len = np.clip(self.horizon - t_in_segment, 1, self.horizon).astype(np.int32)
        init_mean = self._carry_mean.copy()
        init_mean[np.arange(self.horizon)[None, :] >= valid_len[:, None]] = 0.0
        init_var = np.broadcast_to(
            self.mppi_init_var_arr, (n_envs, self.horizon, self.act_dim)).copy()
        shifted_elites = (jnp.asarray(self._carry_elites)
                          if self.mppi_num_shift_elites > 0 else None)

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
        self._carry_mean = self._shift_carry_mean(np.asarray(new_mean, dtype=np.float32))
        if self.mppi_num_shift_elites > 0:
            kept = jax.device_get(new_elites[:, : self.mppi_num_shift_elites])
            self._carry_elites = self._shift_carry_elites(np.asarray(kept, dtype=np.float32))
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
            high_action = jnp.zeros((n_envs, self.subgoal_dim), dtype=jnp.float32)

        if not np.any(need_new_goal_np):
            subgoal_for_step = np.asarray(subgoal, dtype=np.float32)
            high_action_for_step = np.asarray(high_action, dtype=np.float32)
        else:
            subgoal_for_step, high_action_for_step = self._compute_subgoal_jit(
                state,
                jnp.asarray(obs['observation']),
                jnp.asarray(obs['desired_goal']),
                jnp.asarray(subgoal),
                jnp.asarray(high_action),
                jnp.asarray(need_new_goal_np),
                key,
                deterministic=deterministic,
            )
            subgoal_for_step, high_action_for_step = jax.device_get(
                (subgoal_for_step, high_action_for_step)
            )

        low_action = self._batch_mpc_actions(
            state, mpc_state, subgoal_for_step, t_in_segment_np)
        return low_action, {
            't_in_segment': t_in_segment_np,
            'subgoal': subgoal_for_step,
            'high_action': high_action_for_step,
        }

    # -----------------------------------------------------------------------
    # Data collection
    # -----------------------------------------------------------------------

    @staticmethod
    def _env_metrics(info: dict) -> dict:
        """The env's per-step ``debug/`` metrics, for the episode tracker."""
        return {
            key: np.asarray(value, dtype=np.float64)
            for key, value in info.items()
            if key.startswith("debug/")
        }

    def _push_segments(self, current_t, terminated, truncated, next_observation,
                       desired_goal):
        """Store the segments that end at this step; return the envs that are done."""
        dones = terminated | truncated
        push_mask = (current_t == self.horizon - 1) | dones
        if np.any(push_mask):
            idx = np.where(push_mask)[0]
            self.high_buffer.add_batch(HighLevelExperience(
                start_obs=self._high_seg_start_obs[idx],
                start_goal=self._high_seg_start_goal[idx],
                reward=self._high_seg_reward_sum[idx],
                done=terminated[idx],
                final_obs=np.concatenate(
                    [next_observation[idx], desired_goal[idx]], axis=-1
                ),
                state_arr=self._high_seg_state_arr[idx],
                action_arr=self._high_seg_action_arr[idx],
                segment_length=(current_t[idx] + 1).astype(np.int32),
            ))
        return dones

    def warmup(self, cfg, env):
        obs, _ = env.reset()
        observation = obs['observation']
        desired_goal = obs['desired_goal']
        sg_dim = int(self.subgoal_dim)
        n_envs = int(cfg.n_train_envs)

        # Uniform random displacements in the actor's [-1, 1] range.
        low = -np.ones((1, sg_dim), dtype=np.float32)
        high = np.ones((1, sg_dim), dtype=np.float32)
        high_action = (
            (high - low) * np.random.rand(n_envs, sg_dim) + low
        ).astype(np.float32)
        current_goal_representation = np.asarray(jax.device_get(
            self.latent_high.get_goal_representation(
                self._warmup_latent_high_state, observation
            )
        ), dtype=np.float32)
        subgoal = self._absolute_subgoal(current_goal_representation, high_action)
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
                current_goal_representation = np.asarray(jax.device_get(
                    self.latent_high.get_goal_representation(
                        self._warmup_latent_high_state,
                        observation[start_mask],
                    )
                ), dtype=np.float32)
                subgoal[start_mask] = self._absolute_subgoal(
                    current_goal_representation, high_action[start_mask]
                )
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
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_observation = next_obs['observation']

            self.low_buffer.add_batch(self._make_low_experience(
                observation, action, terminated, next_observation, subgoal,
            ))
            self._high_seg_state_arr[self._env_idx, current_t, :] = observation
            self._high_seg_action_arr[self._env_idx, current_t, :] = action
            self._high_seg_reward_sum += reward.astype(np.float32)
            dones = self._push_segments(current_t, terminated, truncated,
                                        next_observation, desired_goal)

            if dones.any():
                next_obs, _ = env.reset(options={'reset_mask': dones})
            observation = next_obs['observation']
            desired_goal = next_obs['desired_goal']
            obs = next_obs
            step += cfg.n_train_envs

        return obs, step, {
            'ep_returns': reward,
            'dones': dones,
            **self._env_metrics(info),
        }

    def sample(
        self, cfg, env, policy_fn, state,
        obs: np.ndarray, sample_key: jax.Array, policy_aux: dict
    ):
        current_t = (elapsed_steps(env) % self.horizon).astype(np.int32)

        sample_key, r1 = jax.random.split(sample_key, 2)
        policy_aux = {**policy_aux, 't_in_segment': current_t}
        action = policy_fn(state, obs, r1, **policy_aux)
        action, policy_aux = action if isinstance(action, tuple) else (action, {})
        action = jax.device_get(action).astype(np.float32)

        subgoal = policy_aux['subgoal']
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

        self.low_buffer.add_batch(self._make_low_experience(
            observation, action, terminated, next_observation, subgoal,
        ))
        self._high_seg_state_arr[self._env_idx, current_t, :] = observation
        self._high_seg_action_arr[self._env_idx, current_t, :] = action
        self._high_seg_reward_sum += reward.astype(np.float32)
        dones = self._push_segments(current_t, terminated, truncated,
                                    next_observation, desired_goal)

        if dones.any():
            next_obs, _ = env.reset(options={'reset_mask': dones})

        return next_obs, policy_aux, {
            'ep_returns': reward,
            'dones': dones,
            **self._env_metrics(info),
        }

    # -----------------------------------------------------------------------
    # Learning
    # -----------------------------------------------------------------------

    def update(self, state, low_level_experience, high_level_experience, key,
               step) -> Tuple[TrainState, dict]:
        key, latent_update_key, _ = jax.random.split(key, 3)
        new_state, info = self.latent_high.update(
            state, low_level_experience, high_level_experience, latent_update_key, step,
        )
        return new_state, {f"latent_high_model/{k}": v for k, v in info.items()}

    def update_logic(self, cfg, update_fn, state, key, step):
        key, relabel_key, update_key = jax.random.split(key, 3)
        low_experience = self.low_buffer.sample(cfg.batch_size)
        high_experience = self.high_buffer.sample(cfg.batch_size)
        high_experience = self.relabel_high_level_experience(
            state, high_experience, relabel_key)
        return update_fn(
            state, low_experience, high_experience, update_key, jnp.int32(step)
        )

    def relabel_high_level_experience(self, state, high_level_experience, key):
        """Off-policy correction of a sampled segment's displacement.

        Of the stored displacement and ``num_of_candidates`` Gaussian perturbations of
        it, keep the one whose subgoal is closest, in the planner's goal space, to the
        state the segment actually reached.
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

        f0_now = goal_repr(start_obs[..., : self.obs_dim])
        f_final_now = goal_repr(final_obs[..., : self.obs_dim])

        b, g = start_goal.shape
        key, noise_key = jax.random.split(key)
        noise = jax.random.normal(noise_key, (b, self.num_of_candidates, g))
        random_disp = jnp.clip(
            start_goal[:, None, :] + self.relabel_noise_std * noise, -1.0, 1.0)
        candidates = jnp.concatenate(
            [start_goal[:, None, :], random_disp], axis=1
        )

        g_abs = self._absolute_subgoal(f0_now[:, None, :], candidates)
        dist = jnp.linalg.norm(f_final_now[:, None, :] - g_abs, axis=-1)
        best_idx = jnp.argmin(dist, axis=1)
        return jnp.take_along_axis(
            candidates, best_idx[:, None, None], axis=1
        )[:, 0, :]
