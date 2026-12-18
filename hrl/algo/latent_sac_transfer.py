"""SAC_LATENT for goal-representation transfer.

Loads a source run's checkpoint and then trains only the high-level critic, actor and
entropy temperature. The encoder, latent dynamics model, imitator Q and goal
representation (with its running statistics) stay at the loaded values, and the
planner's copies of them are set equal to them. Optimizer state starts fresh.
"""

import logging
import os.path as op
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
from flax.serialization import from_state_dict

from .common import TrainState
from .latent_sac import SAC_LATENT, soft_crossentropy, percentile_scale

logger = logging.getLogger(__name__)

# Checkpoint directory naming of OffPolicyTrainer.get_ckpt_manager.
CKPT_STEP_PREFIX = "step"
CKPT_STEP_FORMAT_FIXED_LENGTH = 7


def assert_matching_shapes(template: TrainState, loaded: TrainState, source: str) -> None:
    """Raise unless every restored array has the shape this algorithm expects."""
    want, _ = jax.tree_util.tree_flatten_with_path(template)
    got, _ = jax.tree_util.tree_flatten_with_path(loaded)
    bad = [
        (jax.tree_util.keystr(path), jnp.shape(w), jnp.shape(g))
        for (path, w), (_, g) in zip(want, got)
        if jnp.shape(w) != jnp.shape(g)
    ]
    if bad:
        listed = "\n  ".join(
            f"{name}: this run wants {w}, the checkpoint has {g}"
            for name, w, g in bad[:8]
        )
        more = "" if len(bad) <= 8 else f"\n  ... and {len(bad) - 8} more"
        raise ValueError(
            f"the checkpoint in {source!r} was written by a run with different "
            f"network shapes:\n  {listed}{more}\nUse the source run's "
            "algo.subgoal_dim, algo.latent_dim, algo.hidden_dims and image_input, on a "
            "task with the same goal dimension."
        )


def open_source_checkpoints(run_dir: str) -> ocp.CheckpointManager:
    """A manager over the ``checkpoints/`` of a run directory."""
    folder = op.abspath(op.join(run_dir, "checkpoints"))
    if not op.isdir(folder):
        raise FileNotFoundError(
            f"no checkpoints/ directory under {run_dir!r}; transfer_checkpoint_path is "
            "the source run directory."
        )
    return ocp.CheckpointManager(
        folder,
        ocp.Checkpointer(ocp.PyTreeCheckpointHandler()),
        options=ocp.CheckpointManagerOptions(
            step_prefix=CKPT_STEP_PREFIX,
            step_format_fixed_length=CKPT_STEP_FORMAT_FIXED_LENGTH,
        ),
    )


class SAC_LATENT_TRANSFER(SAC_LATENT):
    """:class:`SAC_LATENT` that trains only the high-level critic, actor and temperature."""

    #: Loaded from the source run and never updated.
    FROZEN_KEYS: Tuple[str, ...] = (
        "encoder",
        "dynamics_model",
        "q_value_model",
        "goal_representation_model",
    )
    #: Loaded from the source run and trained.
    TRAINED_KEYS: Tuple[str, ...] = ("critic", "actor", "log_alpha")

    #: Weight of the critic loss, as in SAC_LATENT's combined loss.
    CRITIC_LOSS_WEIGHT: float = 0.001

    def __init__(
        self,
        *args,
        transfer_checkpoint_path: Optional[str] = None,
        transfer_checkpoint_step: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.transfer_checkpoint_path = (
            None if transfer_checkpoint_path is None else str(transfer_checkpoint_path)
        )
        self.transfer_checkpoint_step = (
            None if transfer_checkpoint_step is None else int(transfer_checkpoint_step)
        )

    def init_train_state(self, cfg) -> TrainState:
        state = super().init_train_state(cfg)
        if self.transfer_checkpoint_path is None:
            logger.warning("%s has no transfer_checkpoint_path; nothing is loaded.",
                           type(self).__name__)
        else:
            state = self.load_transfer_checkpoint(state)
        return self.pin_planning_copies(state)

    def load_transfer_checkpoint(self, state: TrainState) -> TrainState:
        """Fill ``state``'s networks from the source run."""
        manager = open_source_checkpoints(self.transfer_checkpoint_path)
        step = self.transfer_checkpoint_step
        if step is None:
            step = manager.latest_step()
            if step is None:
                raise FileNotFoundError(
                    "no checkpoint steps found under "
                    f"{op.join(self.transfer_checkpoint_path, 'checkpoints')!r}"
                )
        available = manager.all_steps()
        if step not in available:
            raise FileNotFoundError(
                f"step {step} is not in {self.transfer_checkpoint_path!r}; "
                f"available steps are {sorted(available)}"
            )

        try:
            loaded = from_state_dict(state, manager.restore(step))
        except Exception as exc:
            raise ValueError(
                f"could not load the checkpoint at step {step} of "
                f"{self.transfer_checkpoint_path!r}: its structure does not match."
            ) from exc
        assert_matching_shapes(
            state, loaded, f"{self.transfer_checkpoint_path} step {step}"
        )

        variables = dict(state.variables)
        ema_variables = dict(state.ema_variables)
        for key_name in self.FROZEN_KEYS + self.TRAINED_KEYS:
            variables[key_name] = loaded.variables[key_name]
        variables["value_scale"] = loaded.variables["value_scale"]
        ema_variables["critic"] = loaded.ema_variables["critic"]
        logger.info("%s: loaded %s step %d.", type(self).__name__,
                    self.transfer_checkpoint_path, step)
        return state.replace(variables=variables, ema_variables=ema_variables)

    def pin_planning_copies(self, state: TrainState) -> TrainState:
        """Set the planner's copies equal to the frozen networks."""
        ema_variables = dict(state.ema_variables)
        for key_name in self._ema_tracked_keys:
            ema_variables[key_name] = state.variables[key_name]
        return state.replace(ema_variables=ema_variables)

    def update(self, state, low_level_experience, high_level_experience, key, step):
        """One gradient step on the critic, the actor and the temperature."""
        start_obs = high_level_experience.start_obs
        final_goal_high = start_obs[..., self.obs_dim:]
        start_obs = start_obs[..., :self.obs_dim]
        start_goal = high_level_experience.start_goal

        final_obs = high_level_experience.final_obs[..., :self.obs_dim]
        high_reward = high_level_experience.reward
        done_high = high_level_experience.done.astype(jnp.float32)

        # The same key slots as SAC_LATENT.update.
        key, actor_key, global_key = jax.random.split(key, 3)
        _, action_key, _, target_q_key2, value_dropout_key = jax.random.split(
            global_key, 5
        )

        frozen = {name: state.variables[name] for name in self.FROZEN_KEYS}
        log_alpha = (
            state.variables['log_alpha'] if self.auto_alpha
            else jnp.log(self.alpha_value)
        )

        z_start_obs = self.encoder.apply(frozen['encoder'], start_obs)
        z_final_obs = self.encoder.apply(frozen['encoder'], final_obs)

        def critic_loss_fn(critic_params):
            next_action, next_log_prob = self._sample_action(
                state.variables['actor'], z_final_obs, final_goal_high, action_key
            )
            next_action = jax.lax.stop_gradient(next_action)

            target_q_values, _ = self._q_values(
                state.ema_variables['critic'], z_final_obs, next_action,
                final_goal_high, key=target_q_key2,
            )
            target_q = self._reduce_target_q(target_q_values, target_q_key2)
            alpha = (
                jnp.exp(log_alpha) if log_alpha is not None else self.alpha_value
            )
            target_q = target_q - alpha * next_log_prob
            td_target = jax.lax.stop_gradient(
                self.reward_scale * high_reward
                + (1.0 - done_high) * self.gamma * target_q
            )

            q_logits = self._q_logits(
                critic_params, z_start_obs, start_goal, final_goal_high,
                key=value_dropout_key, use_train=True,
            )
            critic_loss = soft_crossentropy(
                q_logits, td_target, self.symlog_min, self.symlog_max, self.num_bins
            ).mean()
            info = {
                'critic_loss': critic_loss,
                'total_loss': self.CRITIC_LOSS_WEIGHT * critic_loss,
                'td_target': td_target.mean(),
                'target_q': target_q.mean(),
            }
            return self.CRITIC_LOSS_WEIGHT * critic_loss, info

        (_, critic_info), critic_grads = jax.value_and_grad(
            critic_loss_fn, has_aux=True
        )(state.variables['critic'])

        new_variables = dict(state.variables)
        new_opt_state = dict(state.opt_state)
        critic_updates, new_opt_state['critic'] = self.critic_opt.update(
            critic_grads, state.opt_state['critic'], state.variables['critic']
        )
        new_variables['critic'] = optax.apply_updates(
            state.variables['critic'], critic_updates
        )

        actor_z = jax.lax.stop_gradient(z_start_obs)

        def actor_loss_fn(actor_params):
            _, value_dropout_key, action_key = jax.random.split(actor_key, 3)
            act, log_prob = self._sample_action(
                actor_params, actor_z, final_goal_high, action_key
            )
            q, _ = self._q_values(
                new_variables['critic'], actor_z, act, final_goal_high,
                key=value_dropout_key, use_train=True,
            )
            q_mean = q.mean(axis=0)
            new_scale = jnp.maximum(
                percentile_scale(
                    q_mean, state.variables['value_scale'], tau=self.value_scale_tau
                ),
                1.0,
            )
            alpha = (
                jnp.exp(log_alpha) if log_alpha is not None else self.alpha_value
            )
            actor_loss = (
                alpha * log_prob - q_mean / jax.lax.stop_gradient(new_scale)
            ).mean()
            info = {
                'actor_loss': actor_loss,
                'entropy': -log_prob.mean(),
                'alpha': alpha,
                'q_mean': q_mean.mean(),
                'value_scale': new_scale,
            }
            return actor_loss, (info, log_prob)

        (_, actor_aux), actor_grads = jax.value_and_grad(
            actor_loss_fn, has_aux=True
        )(new_variables['actor'])
        actor_info, log_prob = actor_aux
        actor_updates, new_opt_state['actor'] = self.actor_opt.update(
            actor_grads, state.opt_state['actor'], new_variables['actor']
        )
        new_variables['actor'] = optax.apply_updates(
            new_variables['actor'], actor_updates
        )
        new_variables['value_scale'] = actor_info['value_scale']

        alpha_info = {}
        if self.auto_alpha:

            def alpha_loss_fn(alpha_params):
                alpha_loss = -(
                    alpha_params * (log_prob + self.target_entropy)
                ).mean()
                return alpha_loss, {'alpha_loss': alpha_loss}

            (_, alpha_info), alpha_grads = jax.value_and_grad(
                alpha_loss_fn, has_aux=True
            )(new_variables['log_alpha'])
            alpha_updates, new_opt_state['log_alpha'] = self.alpha_opt.update(
                alpha_grads, state.opt_state['log_alpha'],
                new_variables['log_alpha'],
            )
            new_variables['log_alpha'] = optax.apply_updates(
                new_variables['log_alpha'], alpha_updates
            )

        # Only the target critic moves; the planner's copies stay pinned.
        new_ema_variables = dict(state.ema_variables)
        new_ema_variables['critic'] = optax.incremental_update(
            new_variables['critic'], state.ema_variables['critic'], self.tau)

        state = state.replace(
            variables=new_variables,
            ema_variables=new_ema_variables,
            opt_state=new_opt_state,
        )
        return state, {**critic_info, **actor_info, **alpha_info}
