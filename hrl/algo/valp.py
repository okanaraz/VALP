"""VALP: a high-level SAC that sets subgoals in a learned goal space, and an iCEM
planner that reaches them through a learned latent world model.

* **High level**: SAC over ``[observation, desired_goal]`` emits a displacement in the
  goal space; the subgoal is the current goal representation plus that displacement.
* **Low level**: iCEM (Pinneri et al., 2021) rolls the latent dynamics forward and
  minimizes ``||f(z_t) - subgoal||``, optionally weighted by a learned termination
  head. It re-plans at every environment step, warm-started from the previous plan,
  using the planning copies of the networks kept by ``SAC_LATENT``.
* **Off-policy correction**: sampled high-level segments have their displacement
  relabeled once per training step (``relabel_high_level_experience``).
"""

from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np
from hrl.utils.vec_env import elapsed_steps as vec_elapsed_steps
import os.path as op

from .latent_sac import SAC_LATENT
from .jepa_sac import SAC_JEPA
from .pixel_sac import SAC_PIXEL
from .state_sac import SAC_STATE
from .common import Algorithm, DualDtypeWrapper, TrainState, resolve_dtype
from hrl.utils import Experience, HighLevelExperience
from hrl.utils.buffer import HighLevelReplayBuffer, ExperienceReplayBuffer
from hrl.utils.frame_ring import FrameRing, PixelHighLevelReplayBuffer, PixelReplayBuffer



def _colored_noise_spectrum(horizon, beta):
    """``(s_scale, sigma)``: per-frequency amplitudes of noise with PSD ``~ 1/f^beta``
    over ``horizon`` steps, and the normaliser back to unit variance."""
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
    """VALP. The defaults are ``configs/algo/valp.yaml``'s.

    Parameters
    ----------
    obs_dim, act_dim:
        Environment observation and action dimensions.
    hidden_dims, gamma, tau, lr, alpha, alpha_lr:
        High-level SAC settings.
    high_target_entropy:
        Entropy target of the high level; ``None`` is ``-subgoal_dim``.
    high_buffer_size, low_buffer_size:
        Replay buffer capacities (segments, transitions).
    high_level_reward_scale:
        Scale of the summed segment reward in the high-level TD target.
    horizon:
        Low-level steps per subgoal.
    subgoal_dim:
        Dimension of the learned goal space.
    goal_dim:
        Width of the task goal; ``None`` is PushT's 4.
    num_of_candidates, relabel_noise_std:
        Off-policy correction: number and std of the Gaussian candidates around the
        stored displacement.
    mppi_population_size, mppi_elite_size, mppi_num_iterations, mppi_alpha, mppi_init_var:
        iCEM population, elite set, iterations, momentum and initial variance.
    mppi_colored_noise_beta, mppi_population_decay, mppi_keep_elites_fraction,
    mppi_shift_elites_fraction:
        iCEM's colored-noise exponent, population decay, and the fractions of the
        elite set kept across iterations and shifted to the next step.
    mppi_seed:
        Seed of the planner.
    latent_dim:
        Width of the encoder latent.
    latent_tau:
        Polyak rate of the planning copies of the encoder, dynamics, goal
        representation and done head.
    imitator_q_weight:
        Weight of the loss that trains the goal representation.
    done_head, done_loss_weight, done_pos_frac, mppi_done_weight:
        Termination head on ``z``: whether it is used, its loss weight, the share of
        terminal transitions in its batches, and its weight in the planner's cost.
    goal_repr_min_std, goal_repr_std_weight:
        Hinge on the per-dimension std of the goal head's projection; 0 is off.
    critic_loss_weight:
        Weight of the critic loss in the combined model loss.
    goal_repr_scale, goal_repr_stats_momentum, goal_repr_var_momentum:
        Goal head ``f(z) = c * tanh((y - mu) / (sigma * c))``: its bound ``c`` and the
        EMA rates of ``mu`` and ``sigma`` (``None``: ``goal_repr_stats_momentum``).
    state_dynamics_path, state_dynamics_step:
        VALP-WM from state: a ``scripts/pretrain_dynamics.py`` run and its checkpoint
        (``None``: the latest), planned in frozen.
    state_dynamics_frameskip, state_dynamics_action_scale:
        The env's frameskip and action scale, checked against the world model's.
    jepa_dynamics_path, jepa_dynamics_step:
        VALP-WM from pixels: a JEPA pretraining run and its checkpoint.
    infer_dtype:
        Compute dtype of the networks while planning.
    pixel_obs, pixel_image_size, pixel_frame_stack, pixel_encoder_channels:
        VALP from pixels: frame stacks in, a convolutional encoder trained online.
    pixel_frameskip:
        The env's frameskip; has to be 1 from pixels.
    """

    def __init__(
        self,
        obs_dim,
        act_dim,
        # High-level policy
        hidden_dims=None,
        gamma=0.99,
        tau=0.005,
        lr=3e-4,
        high_buffer_size=300_000,
        low_buffer_size=1_000_000,
        alpha=1,
        alpha_lr=7e-3,
        high_target_entropy=3.0,
        horizon=10,
        subgoal_dim=6,
        goal_dim=None,
        num_of_candidates=256,
        high_level_reward_scale=1,
        # iCEM
        mppi_population_size=300,
        mppi_elite_size=30,
        mppi_num_iterations=5,
        mppi_alpha=0.1,
        mppi_init_var=0.1,
        mppi_colored_noise_beta=3.0,
        mppi_population_decay=1.25,
        mppi_keep_elites_fraction=0.3,
        mppi_seed=0,
        # Latent model
        latent_dim=512,
        latent_tau=0.005,
        imitator_q_weight=1e-4,
        # Termination head
        done_head=True,
        done_loss_weight=0.001,
        done_pos_frac=0.25,
        mppi_done_weight=1.0,
        # Goal-head std hinge
        goal_repr_min_std=0.05,
        goal_repr_std_weight=0.001,
        critic_loss_weight=0.001,
        # Goal-representation head
        goal_repr_scale=5.0,
        goal_repr_stats_momentum=0.01,
        goal_repr_var_momentum=0.001,
        relabel_noise_std=0.5,
        # VALP-WM from state
        state_dynamics_path=None,
        state_dynamics_step=None,
        state_dynamics_frameskip=None,
        state_dynamics_action_scale=None,
        # VALP-WM from pixels
        jepa_dynamics_path=None,
        jepa_dynamics_step=None,
        mppi_shift_elites_fraction=0.3,
        infer_dtype="bfloat16",
        # VALP from pixels
        pixel_obs=False,
        pixel_image_size=64,
        pixel_frame_stack=3,
        pixel_encoder_channels=(32, 64, 128, 256),
        pixel_frameskip=1,
    ):
        if hidden_dims is None:
            hidden_dims = [256, 256, 256]

        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        if goal_dim is None:
            goal_dim = 4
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

        self.latent_dim = int(latent_dim)
        self.latent_tau = float(latent_tau)
        self.imitator_q_weight = float(imitator_q_weight)
        self.done_head = bool(done_head)
        self.done_pos_frac = float(done_pos_frac)
        self.mppi_done_weight = float(mppi_done_weight)
        if not 0.0 <= self.done_pos_frac <= 1.0:
            raise ValueError("done_pos_frac must lie in [0, 1]")
        self.critic_loss_weight = float(critic_loss_weight)
        self.goal_repr_scale = float(goal_repr_scale)
        self.goal_repr_stats_momentum = float(goal_repr_stats_momentum)
        self.goal_repr_var_momentum = goal_repr_var_momentum

        # High-level policy
        self.pixel_obs = bool(pixel_obs)
        self.pixel_image_size = int(pixel_image_size)
        self.pixel_frame_stack = int(pixel_frame_stack)
        if self.pixel_obs:
            if state_dynamics_path is not None or jepa_dynamics_path is not None:
                raise ValueError(
                    "pixel_obs trains its own encoder and dynamics online; it does not "
                    "combine with jepa_dynamics_path or state_dynamics_path")
            if int(pixel_frameskip) != 1:
                raise ValueError(
                    f"pixel_obs needs pusht_frameskip 1, got {pixel_frameskip}: the frame "
                    "ring rebuilds a stack from one frame per env step")
            if self.done_head:
                raise ValueError(
                    "done_head is not available with pixel_obs (algo=valp_pixels): the "
                    "frame ring does not sample terminal transitions; set "
                    "algo.done_head=False")
            high_level_cls = SAC_PIXEL
            high_level_kwargs = dict(
                image_size=self.pixel_image_size,
                frame_stack=self.pixel_frame_stack,
                encoder_channels=tuple(pixel_encoder_channels),
            )
        elif jepa_dynamics_path is not None:
            if state_dynamics_path is not None:
                raise ValueError(
                    "jepa_dynamics_path and state_dynamics_path are different setups; "
                    "set one of them")
            high_level_cls = SAC_JEPA
            high_level_kwargs = dict(
                jepa_checkpoint_path=jepa_dynamics_path,
                jepa_checkpoint_step=jepa_dynamics_step,
                expected_frameskip=state_dynamics_frameskip,
                expected_action_scale=state_dynamics_action_scale,
            )
            from hrl.envs.pusht import JEPA_GOAL_DIM
            # The observation is the latent and the appended achieved goal.
            self.latent_dim = self.obs_dim - JEPA_GOAL_DIM
        elif state_dynamics_path is not None:
            high_level_cls = SAC_STATE
            high_level_kwargs = dict(
                dynamics_checkpoint_path=state_dynamics_path,
                dynamics_checkpoint_step=state_dynamics_step,
                expected_frameskip=state_dynamics_frameskip,
                expected_action_scale=state_dynamics_action_scale,
            )
            self.latent_dim = self.obs_dim
        else:
            high_level_cls = SAC_LATENT
            high_level_kwargs = {}

        self.latent_high = high_level_cls(
            **high_level_kwargs,
            obs_dim=self.obs_dim,
            low_level_act_dim=self.act_dim,
            subgoal_dim=self.subgoal_dim,
            hidden_dims=hidden_dims,
            gamma=gamma,
            tau=tau,
            reward_scale=high_level_reward_scale,
            lr=lr,
            alpha_lr=alpha_lr,
            alpha=alpha,
            target_entropy=(None if high_target_entropy is None
                            else float(high_target_entropy)),
            latent_dim=self.latent_dim,
            latent_tau=self.latent_tau,
            goal_dim=self.goal_dim,
            imitator_q_weight=self.imitator_q_weight,
            critic_loss_weight=self.critic_loss_weight,
            goal_repr_scale=self.goal_repr_scale,
            goal_repr_stats_momentum=self.goal_repr_stats_momentum,
            goal_repr_var_momentum=self.goal_repr_var_momentum,
            done_head=self.done_head,
            done_loss_weight=float(done_loss_weight),
            goal_repr_min_std=float(goal_repr_min_std),
            goal_repr_std_weight=float(goal_repr_std_weight),
        )

        # Planner settings
        self.mppi_population_size = mppi_population_size
        self.mppi_elite_size = mppi_elite_size
        self.mppi_num_iterations = mppi_num_iterations
        self.mppi_alpha = mppi_alpha
        self.mppi_colored_noise_beta = mppi_colored_noise_beta
        self.mppi_population_decay = mppi_population_decay
        self.mppi_keep_elites_fraction = mppi_keep_elites_fraction
        self.mppi_shift_elites_fraction = mppi_shift_elites_fraction
        self.infer_dtype = infer_dtype
        self._derive_mppi_settings()

        self.mppi_init_var_arr = self._action_vector(
            mppi_init_var, "mppi_init_var"
        )

        self.mppi_seed = int(mppi_seed)
        self.low_buffer_size = int(low_buffer_size)
        # Replaced with the environment's bounds before collection.
        self._action_low = -np.ones(self.act_dim, dtype=np.float32)
        self._action_high = np.ones(self.act_dim, dtype=np.float32)
        self._env_action_low = self._action_low.copy()
        self._env_action_high = self._action_high.copy()

        self._mppi_key = None
        self._mppi_plan_jit = None
        self._plan_encoder = None
        self._plan_dynamics = None
        self._plan_goal_representation = None

        # Segment tracking buffers (allocated in init_train_state)
        self._high_seg_start_obs = None
        self._high_seg_start_goal = None
        self._high_seg_reward_sum = None

        # Warm-start carry
        self._carry = {}
        self._carry_mean = None
        self._carry_elites = None

    # -----------------------------------------------------------------------
    # Planner settings
    # -----------------------------------------------------------------------

    def _derive_mppi_settings(self):
        """Coerce and validate the planner settings, then size the populations."""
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
            raise ValueError(
                "mppi_population_decay must be >= 1.0 (1.0 = flat population)"
            )
        self.mppi_keep_elites_fraction = float(self.mppi_keep_elites_fraction)
        if not 0.0 <= self.mppi_keep_elites_fraction <= 1.0:
            raise ValueError("mppi_keep_elites_fraction must lie in [0, 1]")
        self.infer_dtype = resolve_dtype(self.infer_dtype)

        self.mppi_num_keep_elites = int(
            round(self.mppi_keep_elites_fraction * self.mppi_elite_size)
        )
        # Per-iteration population, floored at twice the elite set.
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
        """Adopt the environment's action-space bounds."""
        action_space = getattr(env, "single_action_space", env.action_space)
        low = self._action_vector(action_space.low, "environment action low")
        high = self._action_vector(action_space.high, "environment action high")
        if np.any(~np.isfinite(low)) or np.any(~np.isfinite(high)):
            raise ValueError("the planner requires finite environment action bounds")
        if np.any(low >= high):
            raise ValueError("Every action lower bound must be below its upper bound")
        if np.array_equal(low, self._env_action_low) and np.array_equal(
            high, self._env_action_high
        ):
            return
        self._env_action_low = low
        self._env_action_high = high
        self._action_low = low
        self._action_high = high
        self._init_mpc()

    # -----------------------------------------------------------------------
    # Train-state management
    # -----------------------------------------------------------------------

    def init_train_state(self, cfg):
        n = cfg.n_train_envs
        if self.pixel_obs:
            # A pixel segment is stored as frame ids (-1: unknown).
            self._high_seg_start_obs = None
            self._high_seg_start_frame = np.full(n, -1, dtype=np.int64)
        else:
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
        if self.pixel_obs:
            # One ring of frames shared by both levels.
            ring = FrameRing(self.low_buffer_size, self.pixel_image_size,
                             self.pixel_frame_stack, cfg.n_train_envs)
            self.low_buffer = PixelReplayBuffer(ring, act_dim=act_dim, seed=cfg.seed)
            self.high_buffer = PixelHighLevelReplayBuffer(
                ring, self.high_buffer_size, subgoal_dim=self.subgoal_dim,
                goal_dim=self.goal_dim, seed=cfg.seed)
            return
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
        if self.pixel_obs:
            raise FileNotFoundError("pixel replay buffers are not saved, so none can be loaded")
        self.low_buffer = self.low_buffer.__class__.load(
            op.join(path, 'buffers', f'low_replay_buffer_{resume_step}.pkl'))
        self.high_buffer = self.high_buffer.__class__.load(
            op.join(path, 'buffers', f'high_replay_buffer_{resume_step}.pkl'))

    def save_buffer(self, path, step):
        if self.pixel_obs:
            return
        self.low_buffer.save(
            op.join(path, 'buffers', f'low_replay_buffer_{step}.pkl'))
        self.high_buffer.save(
            op.join(path, 'buffers', f'high_replay_buffer_{step}.pkl'))

    # -----------------------------------------------------------------------
    # High-level policy
    # -----------------------------------------------------------------------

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
        # The subgoal is anchored in the planning copies' goal space.
        ema_state = state.replace(variables=state.ema_variables)
        current_goal_representation = self.latent_high.get_goal_representation(
            ema_state, observation
        )
        new_subgoal = current_goal_representation + new_high_action
        mask = need_new_goal[:, None]
        return (
            jnp.where(mask, new_subgoal, subgoal),
            jnp.where(mask, new_high_action, high_action),
        )

    # -----------------------------------------------------------------------
    # Planner networks (computed at infer_dtype)
    # -----------------------------------------------------------------------

    def _encode(self, encoder_params, model_obs):
        return self._plan_encoder.apply(encoder_params, model_obs)

    def _goal_representation(self, goal_representation_params, z):
        return self._plan_goal_representation.apply(
            goal_representation_params, z
        ).astype(jnp.float32)

    def _rollout_latent(self, dynamics_params, z0, actions):
        """Roll an action sequence through the latent dynamics."""
        def step(z, u):
            z_next = self._plan_dynamics.apply(dynamics_params, z, u)
            return z_next, z_next

        _, z_traj = jax.lax.scan(step, z0, actions)
        return z_traj

    def _latent_trajectory_value(
        self,
        goal_representation_params,
        z_traj,
        subgoal,
        valid_len,
        *,
        done_params=None,
        done_weight=1.0,
    ):
        """Planner objective (higher is better): minus ``||f(z_t) - subgoal||`` at the
        last of the first ``valid_len`` steps. With the done head each step's distance
        is scaled by the predicted probability that the episode has not ended yet."""
        horizon = z_traj.shape[0]
        represented_traj = self._goal_representation(
            goal_representation_params, z_traj
        )
        goal_value = -jnp.linalg.norm(
            represented_traj - subgoal[None, :], axis=-1
        )
        step_mask = (jnp.arange(horizon) < valid_len).astype(goal_value.dtype)
        if done_params is not None:
            done_logits = self._plan_done.apply(done_params, z_traj).astype(jnp.float32)
            log_cont = jax.nn.log_sigmoid(-done_logits)
            log_cont = log_cont * step_mask
            goal_value = goal_value * jnp.exp(done_weight * jnp.cumsum(log_cont))

        terminal_idx = jnp.clip(valid_len - 1, 0, horizon - 1)
        return jax.lax.dynamic_index_in_dim(
            goal_value, terminal_idx, axis=0, keepdims=False
        )

    # -----------------------------------------------------------------------
    # Population sampling
    # -----------------------------------------------------------------------

    def _colored_noise(self, key, population_size, horizon, act_dim, dtype):
        """Unit-variance action noise ``(population, horizon, act_dim)`` with PSD
        ``~ 1/f**beta`` along the horizon."""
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
        """A population around ``mean`` with variance ``var``, clipped to the action box."""
        horizon = mean.shape[0]
        act_dim = mean.shape[1]
        noise = self._colored_noise(key, population_size, horizon, act_dim, mean.dtype)
        scale = jnp.sqrt(var + 1e-12)
        return jnp.clip(noise * scale + mean, u_low, u_high)

    # -----------------------------------------------------------------------
    # iCEM solver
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
        num_keep_elites,
        rollout_len=None,
        done_params=None,
        done_weight=1.0,
    ):
        """iCEM for one environment: ``(plan, mean, elites)``.

        ``shifted_elites`` (or ``None``) join the first population. ``rollout_len``
        (static) is how many steps each sequence is rolled out and scored.
        """
        z0 = self._encode(encoder_params, x0)

        def score(population):
            if rollout_len is not None:
                population = population[:, :rollout_len]

            def value_one(actions):
                z_traj = self._rollout_latent(dynamics_params, z0, actions)
                return self._latent_trajectory_value(
                    goal_representation_params,
                    z_traj,
                    subgoal,
                    valid_len,
                    done_params=done_params,
                    done_weight=done_weight,
                )

            values = jax.vmap(value_one)(population)
            return jnp.where(jnp.isnan(values), -1e10, values)

        num_iterations = len(population_sizes)
        mean, var = init_mean, init_var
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
            )

            extra = []
            if iteration == 0:
                if shifted_elites is not None:
                    extra.append(shifted_elites)
            elif kept_elites is not None:
                extra.append(kept_elites)
            if iteration == num_iterations - 1:
                extra.append(jnp.clip(mean, u_low, u_high)[None])
            if extra:
                population = jnp.concatenate([population] + extra, axis=0)

            values = score(population)
            elite_values, elite_idx = jax.lax.top_k(values, elite_size)
            elites = population[elite_idx]

            new_mean = elites.mean(axis=0)
            new_var = elites.var(axis=0)
            mean = alpha * mean + (1.0 - alpha) * new_mean
            var = alpha * var + (1.0 - alpha) * new_var

            if num_keep_elites > 0 and iteration < num_iterations - 1:
                kept_elites = elites[:num_keep_elites]

        return jnp.clip(mean, u_low, u_high), mean, elites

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
        done_params=None,
        **solver_kwargs,
    ):
        """One independent iCEM solve per environment."""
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
                done_params=done_params,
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

    def _init_mpc(self):
        self._mppi_key = jax.random.PRNGKey(self.mppi_seed)

        def dual(module):
            return DualDtypeWrapper(
                module, infer_dtype=self.infer_dtype, train_dtype=module.dtype
            )

        self._plan_encoder = dual(self.latent_high.encoder)
        self._plan_dynamics = dual(self.latent_high.dynamics_model)
        self._plan_goal_representation = dual(
            self.latent_high.goal_representation_model
        )
        self._plan_done = (
            dual(self.latent_high.done_model) if self.done_head else None
        )

        u_low = jnp.asarray(self._action_low, dtype=jnp.float32)
        u_high = jnp.asarray(self._action_high, dtype=jnp.float32)

        s_scale, sigma = _colored_noise_spectrum(
            int(self.horizon), self.mppi_colored_noise_beta
        )
        self._noise_s_scale = jnp.asarray(s_scale, dtype=jnp.float32)
        self._noise_sigma = float(sigma)
        # Draws the fresh last action of each shifted elite.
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
                done_weight=float(self.mppi_done_weight),
            ),
            static_argnames=("rollout_len",),
        )

        self._carry = {}
        self._carry_mean = None
        self._carry_elites = None

    # -----------------------------------------------------------------------
    # Warm-start carry
    # -----------------------------------------------------------------------

    def _default_init_var_batched(self, n_envs):
        return np.broadcast_to(
            np.asarray(self.mppi_init_var_arr, dtype=np.float32),
            (n_envs, self.horizon, self.act_dim),
        ).copy()

    def _ensure_carry_storage(self, n_envs):
        """Select the warm-start carry kept for this rollout width (one per width)."""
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

    def _reset_unscored_tail(self, mean, valid_len):
        tail_mask = (
            np.arange(self.horizon)[None, :]
            >= np.asarray(valid_len, dtype=np.int32)[:, None]
        )
        if not np.any(tail_mask):
            return mean
        mean = mean.copy()
        mean[tail_mask] = 0.0
        return mean

    def _shift_carry_mean(self, mean):
        """Shift the plan one step forward, repeating its last action."""
        shifted_mean = np.empty_like(mean)
        shifted_mean[..., :-1, :] = mean[..., 1:, :]
        shifted_mean[..., -1, :] = mean[..., -1, :]
        return shifted_mean

    def _shift_carry_elites(self, elites):
        """Shift kept elites one step forward and append a uniform random action."""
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
        """One low-level action per env: solve, execute the first action, and shift
        the plan one step forward for the next solve."""
        mpc_state = np.asarray(mpc_state, dtype=np.float32)
        subgoal = np.asarray(subgoal, dtype=np.float32)
        t_in_segment = np.asarray(t_in_segment, dtype=np.int32)
        n_envs = mpc_state.shape[0]
        self._ensure_carry_storage(n_envs)
        self._reset_carry_at_segment_start(t_in_segment == 0)

        init_var = self._default_init_var_batched(n_envs)
        # Plan only the steps left in the segment.
        valid_len = np.clip(
            self.horizon - t_in_segment, 1, self.horizon
        ).astype(np.int32)
        init_mean = self._reset_unscored_tail(self._carry_mean.copy(), valid_len)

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
            rollout_len=int(np.max(valid_len)),
            done_params=latent_model_state.ema_variables.get("done_model"),
        )
        plan, new_mean = jax.device_get((plan, new_mean))
        shifted_mean = self._shift_carry_mean(np.asarray(new_mean, dtype=np.float32))

        if self.mppi_num_shift_elites > 0:
            kept = jax.device_get(
                new_elites[:, : self.mppi_num_shift_elites]
            )
            carried_elites = self._shift_carry_elites(
                np.asarray(kept, dtype=np.float32)
            )
        else:
            carried_elites = self._carry_elites

        self._carry_mean = shifted_mean
        self._carry_elites = carried_elites
        self._carry[n_envs] = [shifted_mean, carried_elites]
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
        """Subgoals from the high level, actions from the planner."""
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

        if subgoal is not None and not np.any(need_new_goal_np):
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
    # Environment interaction
    # -----------------------------------------------------------------------

    @staticmethod
    def _env_debug_metrics(info: dict) -> dict:
        """The env's per-step ``debug/...`` diagnostics."""
        return {
            key: np.asarray(value, dtype=np.float64)
            for key, value in info.items()
            if key.startswith("debug/")
        }

    def _store_step(
        self, current_t, observation, desired_goal, action, reward,
        terminated, truncated, next_observation,
    ):
        """Store one vector step in both buffers; returns ``terminated | truncated``."""
        if self.pixel_obs:
            return self._store_pixel_step(
                current_t, desired_goal, action, reward, terminated, truncated,
                observation, next_observation,
            )
        self.low_buffer.add_batch(Experience(
            obs=observation, action=action, done=terminated, next_obs=next_observation))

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
        return dones

    def _store_pixel_step(
        self, current_t, desired_goal, action, reward, terminated, truncated,
        observation, next_observation,
    ):
        """``_store_step`` on the frame ring: frames once, segments as frame ids."""
        obs_ids, next_ids = self.low_buffer.add_step(
            observation, action, terminated, next_observation,
        )
        start_mask = current_t == 0
        self._high_seg_start_frame[start_mask] = obs_ids[start_mask]
        self._high_seg_reward_sum += reward.astype(np.float32)
        dones = terminated | truncated

        push_mask = (current_t == self.horizon - 1) | dones
        if np.any(push_mask):
            idx = np.where(push_mask)[0]
            self.high_buffer.add_segments(
                start_ids=self._high_seg_start_frame[idx],
                final_ids=next_ids[idx],
                start_goal=self._high_seg_start_goal[idx],
                reward=self._high_seg_reward_sum[idx],
                done=terminated[idx],
                desired_goal=desired_goal[idx],
            )
            self._high_seg_start_frame[idx] = -1
        return dones

    def warmup(self, cfg, env):
        """Fill the buffers with random actions and random displacements."""
        self._configure_action_bounds_from_env(env)
        obs, _ = env.reset()
        observation = obs['observation']
        desired_goal = obs['desired_goal']
        sg_dim = int(self.subgoal_dim)
        n_envs = int(cfg.n_train_envs)

        low = -np.ones((1, sg_dim), dtype=np.float32)
        high = np.ones((1, sg_dim), dtype=np.float32)
        high_action = (
            (high - low) * np.random.rand(n_envs, sg_dim) + low
        ).astype(np.float32)
        self._high_seg_reward_sum.fill(0.0)
        step = 0

        while step < cfg.warmup_steps:
            elapsed_steps = vec_elapsed_steps(env)
            current_t = (elapsed_steps % self.horizon).astype(np.int32)

            start_mask = current_t == 0
            if np.any(start_mask):
                n_start = int(start_mask.sum())
                high_action[start_mask] = (
                    (high - low) * np.random.rand(n_start, sg_dim) + low
                ).astype(np.float32)
                self._high_seg_start_goal[start_mask] = high_action[start_mask]
                if not self.pixel_obs:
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

            dones = self._store_step(
                current_t, observation, desired_goal, action, reward,
                terminated, truncated, next_observation,
            )

            if dones.any():
                next_obs, _ = env.reset(options={'reset_mask': dones})
            observation = next_obs['observation']
            desired_goal = next_obs['desired_goal']
            obs = next_obs
            step += cfg.n_train_envs

        return obs, step, {
            'ep_returns': reward,
            'dones': dones,
            **self._env_debug_metrics(info),
        }

    def sample(
        self, cfg, env, policy_fn, state,
        obs: np.ndarray, sample_key: jax.Array, policy_aux: dict
    ):
        """One vector step of the policy, stored in the buffers."""
        elapsed_steps = vec_elapsed_steps(env)
        current_t = (elapsed_steps % self.horizon).astype(np.int32)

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
            if not self.pixel_obs:
                self._high_seg_start_obs[start_mask] = np.concatenate(
                    [observation[start_mask], desired_goal[start_mask]], axis=-1
                )
            self._high_seg_start_goal[start_mask] = high_action[start_mask]
            self._high_seg_reward_sum[start_mask] = 0.0

        next_obs, reward, terminated, truncated, info = env.step(action)
        next_observation = next_obs['observation']

        dones = self._store_step(
            current_t, observation, desired_goal, action, reward,
            terminated, truncated, next_observation,
        )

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
        done_experience=None,
    ) -> Tuple[TrainState, dict]:
        key, latent_update_key, _ = jax.random.split(key, 3)

        new_state, latent_high_info = self.latent_high.update(
            state,
            low_level_experience,
            high_level_experience,
            latent_update_key,
            step,
            done_experience=done_experience,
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

        if self.done_head:
            done_experience = self.low_buffer.sample_done_oversampled(
                cfg.batch_size, self.done_pos_frac)
            state, _update_metrics = update_fn(
                state, low_experience, high_experience, update_key,
                jnp.int32(step), done_experience,
            )
        else:
            state, _update_metrics = update_fn(
                state, low_experience, high_experience, update_key, jnp.int32(step)
            )
        return state, _update_metrics

    # -----------------------------------------------------------------------
    # Off-policy correction
    # -----------------------------------------------------------------------

    def relabel_high_level_experience(self, state, high_level_experience, key):
        """Relabel each sampled segment's displacement with the candidate (the stored
        one, or a Gaussian perturbation of it) whose subgoal is closest to where the
        segment ended, in the planning copies' goal space."""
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
        )  # [B, 1 + num_of_candidates, g]

        g_abs = f0_now[:, None, :] + candidates
        dist = jnp.linalg.norm(f_final_now[:, None, :] - g_abs, axis=-1)

        best_idx = jnp.argmin(dist, axis=1)
        corrected_goal = jnp.take_along_axis(
            candidates, best_idx[:, None, None], axis=1
        )[:, 0, :]
        return corrected_goal
