"""gym-pusht's PushT as a goal-conditioned task.

:class:`PushTGoalEnv` wraps gym-pusht (``gym_pusht/PushT-v0``):

* **Actions** are ``frameskip`` relative targets in [-1, 1]^2, concatenated into
  one ``2 * frameskip`` vector and executed in turn. Each sets the PD target to
  the agent's position plus ``action_scale`` times the action.
* **observation** is the 8 state features of ``hrl/utils/pusht_dataset.py``: agent
  xy, block xy, block angle as (sin, cos), agent velocity.
* **achieved_goal / desired_goal** are the block's pose and the target pose, as
  ``((x - 256) / 256, (y - 256) / 256, sin theta, cos theta)``.
* **Reward** is 0 on success and -1 otherwise. **Success** is the block within
  ``success_pos_px`` pixels and ``success_angle_deg`` degrees of the target, or 95%
  of the target area covered (gym-pusht's own test); it ends the episode.

With ``jepa_path`` (a JEPA pretraining run, ``scripts/pretrain_dynamics.py
--config-name pretrain_jepa``) the ``observation`` is instead that run's frozen
encoding of the last few rendered frames (``hrl/envs/jepa_observation.py``),
followed by the achieved goal (``JEPA_GOAL_DIM`` features). The agent's encoder
drops that tail (``SAC_JEPA``); it stays in the observation, as in the paper runs
(only the replay buffers' shapes depend on it). The goals, reward and success are
unchanged.

With ``image_obs`` the ``observation`` is the last ``frame_stack`` rendered frames,
as one flat uint8 vector of shape ``(S, S, 3 * frame_stack)`` in C order, oldest
frame first along channels (:func:`image_obs_dim`).
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from hrl.utils.pusht_dataset import ARENA_CENTER, ARENA_HALF, FEATURE_NAMES, state_features

#: Width of the achieved goal appended to a JEPA observation (``goal_features``).
JEPA_GOAL_DIM = 4


def image_obs_dim(image_size, frame_stack):
    """Width of an ``image_obs`` observation: a flattened ``(S, S, 3 * frame_stack)`` stack."""
    return int(image_size) * int(image_size) * 3 * int(frame_stack)


#: gym-pusht's target pose (x, y, theta).
STANDARD_GOAL = np.array([256.0, 256.0, np.pi / 4])


def goal_features(pose):
    """Block pose(s) ``[..., 3]`` -> ``[..., 4]`` goal features."""
    pose = np.asarray(pose, dtype=np.float64)
    return np.concatenate(
        [(pose[..., :2] - ARENA_CENTER) / ARENA_HALF, np.sin(pose[..., 2:3]),
         np.cos(pose[..., 2:3])],
        axis=-1,
    ).astype(np.float32)


class PushTGoalEnv(gym.Env):
    """PushT with relative [-1, 1] actions, frameskip and a goal-conditioned observation."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        frameskip=1,
        action_scale=100.0,
        success_pos_px=0.0,
        success_angle_deg=0.0,
        render_mode=None,
        render_size=240,
        jepa_path=None,
        jepa_step=None,
        image_obs=False,
        image_size=64,
        frame_stack=3,
    ):
        from gym_pusht.envs import PushTEnv

        self.frameskip = int(frameskip)
        self.action_scale = float(action_scale)
        self.success_pos_px = float(success_pos_px)
        self.success_angle = np.radians(float(success_angle_deg))
        self.render_mode = render_mode
        # One rendered frame per step of this env.
        self.metadata = {**self.metadata, "render_fps": 10 / self.frameskip}

        self._env = PushTEnv(obs_type="state", render_mode="rgb_array",
                             visualization_width=render_size,
                             visualization_height=render_size)
        self._jepa = None
        self._frames = None
        if image_obs and jepa_path is not None:
            raise ValueError("image_obs observes the frames themselves and jepa_path their "
                             "frozen encoding; set one of them")
        if image_obs:
            from .jepa_observation import FrameStack

            self._frames = FrameStack(image_size, frame_stack)
        if jepa_path is not None:
            from .jepa_observation import JEPAFrames

            self._jepa = JEPAFrames(jepa_path, jepa_step)
            jepa = self._jepa.settings
            # One env step has to be one model step, in the model's action units.
            if (self.frameskip, self.action_scale) != (jepa["frameskip"], jepa["action_scale"]):
                raise ValueError(
                    f"the JEPA run in {jepa_path!r} was trained with frameskip "
                    f"{jepa['frameskip']} and action_scale {jepa['action_scale']}; this env "
                    f"has {self.frameskip} and {self.action_scale}")
        self._goal = STANDARD_GOAL.copy()
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2 * self.frameskip,), dtype=np.float32)

        def box(n):
            return spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)

        if self._frames is not None:
            observation_space = spaces.Box(
                0, 255, shape=(image_obs_dim(image_size, frame_stack),), dtype=np.uint8)
        elif self._jepa is not None:
            observation_space = box(self._jepa.settings["latent_dim"] + JEPA_GOAL_DIM)
        else:
            observation_space = box(len(FEATURE_NAMES))
        self.observation_space = spaces.Dict({
            "observation": observation_space,
            "achieved_goal": box(4),
            "desired_goal": box(4),
        })

    def _frame(self):
        """The scene at 224 px, without the action marker ``render`` draws."""
        from .jepa_observation import SOURCE_SIZE

        return self._env._get_img(self._env._draw(), width=SOURCE_SIZE, height=SOURCE_SIZE,
                                  render_action=False)

    def _frame_stacks(self):
        """The frame stack this env keeps, for either image mode, or None."""
        return self._frames if self._frames is not None else self._jepa

    def _observation(self, state, agent_velocity):
        if self._frames is not None:
            observation = self._frames.stack().reshape(-1)
        elif self._jepa is not None:
            observation = np.concatenate([self._jepa.latent(), goal_features(state[2:5])])
        else:
            observation = state_features(state, agent_velocity)
        return {
            "observation": observation,
            "achieved_goal": goal_features(state[2:5]),
            "desired_goal": goal_features(self._goal),
        }

    def _goal_errors(self, block_pose):
        """Block position error (px) and wrapped angle error (rad) to the goal."""
        pos_err = float(np.linalg.norm(block_pose[:2] - self._goal[:2]))
        angle_err = float(abs((block_pose[2] - self._goal[2] + np.pi) % (2 * np.pi) - np.pi))
        return pos_err, angle_err

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        state, info = self._env.reset(seed=seed, options=options)
        self._goal = np.asarray(self._env.goal_pose, dtype=np.float64)
        if self._frame_stacks() is not None:
            self._frame_stacks().push(self._frame(), reset=True)
        return self._observation(state, info["vel_agent"]), {}

    def step(self, action):
        offsets = np.clip(np.asarray(action, dtype=np.float64).reshape(self.frameskip, 2),
                          -1.0, 1.0)
        contact = False
        for offset in offsets:
            agent = np.asarray(self._env.agent.position)
            target = np.clip(agent + self.action_scale * offset, 0.0, 512.0)
            state, _, covered, _, info = self._env.step(target)
            if self._frame_stacks() is not None:
                self._frame_stacks().push(self._frame())
            contact |= info["n_contacts"] > 0
            pos_err, angle_err = self._goal_errors(state[2:5])
            success = covered or (pos_err < self.success_pos_px
                                  and angle_err < self.success_angle)
            if success:
                break

        obs = self._observation(state, info["vel_agent"])
        dense = -float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
        sparse = float(success) - 1.0
        info = {
            "is_success": success,
            "debug/any_success": float(success),
            "debug/frac_success": float(success),
            "debug/min_goal_dist": pos_err,
            "debug/min_goal_angle_deg": float(np.degrees(angle_err)),
            "debug/max_coverage": float(info["coverage"]),
            "debug/frac_contact": float(contact),
            "debug/dense_reward": dense,
            "debug/sparse_reward": sparse,
        }
        return obs, sparse, bool(success), False, info

    def render(self):
        return self._env.render()

    def close(self):
        self._env.close()
