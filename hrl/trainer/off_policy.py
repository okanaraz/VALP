from typing import Optional
import jax
import numpy as np
from tqdm import tqdm
from tensorboardX import SummaryWriter
from flax.serialization import to_state_dict, from_state_dict
from hrl.utils.misc import hash_config
import wandb
import os
import os.path as op
import orbax.checkpoint as ocp
from hydra.utils import get_class
from omegaconf import OmegaConf
from .misc import EpisodeTracker
import logging
import yaml
from gymnasium.vector.vector_env import AutoresetMode
import glob
from hrl.utils import accumulate_metrics
from hrl.utils.vec_env import elapsed_steps, render_members
from hrl.algo.common import Algorithm
import zipfile
import time
import coloredlogs
from functools import partial
import cv2
from gymnasium.spaces import Dict

from hrl.envs.maze import (describe as describe_env, fixed_goal_id,
                           is_maze_env, make_maze_vec)


logger = logging.getLogger(__name__)


class OffPolicyTrainer:
    """Training loop, evaluation, logging and checkpointing.

    Every evaluation runs two passes: "random" on the training id, whose goal is redrawn
    every episode (logged as ``eval/...``), and "fixed" on its ``...Test`` companion,
    whose goal is the map's ``'g'`` (logged as ``eval/..._fixed``).
    """

    def __init__(self, algo: Algorithm, cfg: OmegaConf, verbose=1):
        self.algo = algo
        self.cfg = cfg
        if not is_maze_env(cfg.env_name):
            raise ValueError(
                f"{cfg.env_name!r} is not one of the environment ids; see hrl/envs/maze.py for "
                f"the ids (AntMaze1-v1, AntMaze-v1, AntPush-v1, AntFall-v1, ...).")

        # Autoreset off: the algorithm resets finished envs with
        # `reset(options={'reset_mask': dones})`.
        self.env = make_maze_vec(
            cfg, cfg.env_name, num_envs=cfg.n_train_envs, seed=cfg.seed,
            vector_kwargs={"autoreset_mode": AutoresetMode.DISABLED})
        print(describe_env(cfg, cfg.env_name, self.env))
        self.eval_env_random = self._make_eval_env(cfg, cfg.env_name, seed=cfg.seed + 1)
        self.eval_env_fixed = self._make_eval_env(
            cfg, fixed_goal_id(cfg.env_name), seed=cfg.seed + 2)
        self.eval_env = self.eval_env_random
        self.verbose = verbose

    def _make_eval_env(self, cfg, env_id, seed):
        """An evaluation env: dense reward whatever `reward_type` is, rendering frames."""
        return make_maze_vec(
            cfg, env_id, num_envs=cfg.n_eval_envs, seed=seed, reward_type="dense",
            render_mode="rgb_array", camera_distance=cfg.eval_camera_distance)

    def setup_train(self, resume_path: Optional[str] = None):
        if resume_path is not None:
            self.output_dir = resume_path
        else:
            self.output_dir = self.get_output_dir()
            os.makedirs(self.output_dir, exist_ok=True)
            self.write_file_contents(self.output_dir)

        self.ep_tracker = EpisodeTracker(self.cfg.n_train_envs)
        if self.cfg.save_every_n_step > 0:
            folder = op.join(self.output_dir, 'checkpoints')
            self.ckptr = self.get_ckpt_manager(folder)

        if self.cfg.use_wandb:
            self.setup_wandb()
        self.logger = SummaryWriter(self.output_dir)

        if self.verbose:
            coloredlogs.install(
                datefmt='%d/%m %H:%M:%S.%f',
                fmt='%(asctime)s %(levelname)s %(message)s',
                level='INFO',
            )
            root_logger = logging.getLogger()
            num = 1
            msg_file = op.join(self.output_dir, 'messages.log')
            while os.path.exists(msg_file):
                msg_file = op.join(self.output_dir, f'messages_{num}.log')
                num += 1
            file_handler = logging.FileHandler(msg_file)
            file_handler.setFormatter(root_logger.handlers[0].formatter)
            for handler in root_logger.handlers[1:]:  # all except stdout
                root_logger.removeHandler(handler)
            root_logger.addHandler(file_handler)

    def compile_algo(self):
        update_fn = jax.jit(self.algo.update)
        policy_fn = self.algo.get_action
        policy_eval = partial(self.algo.get_action, deterministic=True)
        return update_fn, policy_fn, policy_eval

    def train(self, resume_path: Optional[str] = None, resume_step: Optional[int] = None):
        update_fn, policy_fn, policy_eval = self.compile_algo()
        update_metrics = []

        def post_step(key, force_log=False):
            nonlocal update_metrics
            if self.cfg.eval_every_n_step > 0 and (self.step) % self.cfg.eval_every_n_step == 0:
                key, eval_key = jax.random.split(key)
                self.evaluate(policy_eval, self.state, eval_key, log=True)

            if force_log or (self.cfg.log_every_n_step > 0 and self.step % self.cfg.log_every_n_step == 0):
                train_env_dct = self.ep_tracker.reset()
                self.add_scalar({f'train/{k}': v for k, v in train_env_dct.items()})
                if len(update_metrics) > 0:
                    self.add_scalar(accumulate_metrics(update_metrics))
                update_metrics = []

            if self.cfg.save_every_n_step > 0 and self.step % self.cfg.save_every_n_step == 0:
                self.save_checkpoint()

        self.setup_train(resume_path)
        key = jax.random.PRNGKey(self.cfg.seed)

        self.algo.init_buffer(self.env.observation_space["observation"].shape[-1] if type(self.env.observation_space) is Dict else self.env.observation_space.shape[-1],
                              self.env.action_space.shape[-1], self.cfg)
        if resume_path is None:
            assert resume_step is None, "resume_step should be None when resume_path is None"
            self.state = self.algo.init_train_state(self.cfg)
            self.step = 0
        else:
            if resume_step is None:
                ckpts = glob.glob(op.join(resume_path, 'checkpoints', 'step_*'))
                ckpts = [int(op.basename(ckpt)[5:]) for ckpt in ckpts]
                if len(ckpts) == 0:
                    raise ValueError(f"No checkpoints found in {op.join(resume_path, 'checkpoints')}")
                resume_step = max(ckpts)
            try:
                self.algo.load_buffer(resume_path, resume_step)
            except FileNotFoundError as e:
                raise FileNotFoundError(
                    f"No replay buffer for step {resume_step} under "
                    f"{op.join(resume_path, 'buffers')}. A run saved with "
                    f"save_buffers=False cannot be resumed."
                ) from e
            state_dict = self.ckptr.restore(resume_step)
            self.state = self.algo.init_train_state(self.cfg)
            self.state = from_state_dict(self.state, state_dict)
            self.step = resume_step

        # Evaluate the untrained policy at step 0.
        if self.step == 0 and self.cfg.eval_every_n_step > 0:
            key, eval_key = jax.random.split(key)
            self.evaluate(policy_eval, self.state, eval_key, log=True)

        if self.step < self.cfg.warmup_steps:
            obs, self.step, ep_tracker_return = self.algo.warmup(self.cfg, self.env)
            self.ep_tracker.initialize(ep_tracker_return)
            logger.info('Warmup done.')

        pbar = tqdm(
            total=self.cfg.total_steps,
            initial=self.step,
            desc="Steps",
            position=0,
            leave=True
        )

        obs, _ = self.env.reset()
        policy_aux = {}

        while self.step < self.cfg.total_steps:
            key, sample_key, update_key, post_key = jax.random.split(key, 4)

            for _ in range(self.cfg.sample_per_iteration):
                sample_key, r = jax.random.split(sample_key)
                obs, policy_aux, ep_tracker_return = self.algo.sample(self.cfg, self.env, policy_fn, self.state, obs, r, policy_aux)
                self.ep_tracker.step(ep_tracker_return)

            for _ in range(self.cfg.update_per_iteration):
                update_key, r = jax.random.split(update_key)
                self.state, _update_metrics = self.algo.update_logic(self.cfg, update_fn, self.state, r, self.step)
                if _update_metrics:
                    update_metrics.append(_update_metrics)

            post_step(post_key)

            self.step += self.cfg.n_train_envs
            pbar.update(self.cfg.n_train_envs)

        post_step(key, force_log=True)
        if self.cfg.save_every_n_step > 0:
            self.ckptr.wait_until_finished()
        if self.cfg.use_wandb:
            wandb.finish()
        pbar.close()

    def _reduce_eval_metrics(self, metric_steps, dead_idx):
        """Reduce per-step env metrics as in training, masked after each env's first done,
        then average over the eval envs."""
        if not metric_steps or not metric_steps[0]:
            return {}
        n_steps = len(metric_steps)
        lengths = np.minimum(dead_idx, n_steps)
        alive = np.arange(n_steps)[:, None] < dead_idx[None, :]  # [T, n_envs]

        metrics = {}
        for key in metric_steps[0]:
            values = np.stack([step[key] for step in metric_steps])  # [T, n_envs]
            reducer = EpisodeTracker.reducer_for(key)
            if reducer == 'min':
                per_env = np.where(alive, values, np.inf).min(axis=0)
            elif reducer == 'max':
                per_env = np.where(alive, values, -np.inf).max(axis=0)
            else:
                per_env = np.where(alive, values, 0.0).sum(axis=0)
            finite = per_env[np.isfinite(per_env)]
            if finite.size:
                metrics[f'eval/{key}'] = float(finite.mean())
        return metrics

    def _video_size(self, frame):
        """`(width, height)` of the eval videos."""
        height, width = frame.shape[:2]
        max_sz = max(height, width)
        resize_factor = 1 if max_sz <= 120 else 1 / (max_sz // 120)
        return int(width * resize_factor), int(height * resize_factor)

    def _render_eval_frame(self, env, render_all):
        """Render every eval env (stacked on axis 0) or just the first one."""
        frame = render_members(env, first_only=not render_all)
        if not isinstance(frame, (tuple, list)):
            return cv2.resize(frame, self._video_size(frame))
        size = self._video_size(frame[0])
        return np.stack([cv2.resize(f, size) for f in frame])

    def _select_video_env(self, metric_steps, dead_idx):
        """The first eval env that reached its goal, else env 0, and the reason."""
        key = 'debug/any_success'
        if metric_steps and key in metric_steps[0]:
            alive = np.arange(len(metric_steps))[:, None] < dead_idx[None, :]
            values = np.stack([step[key] for step in metric_steps])
            hits = np.where(alive, values, 0.0).max(axis=0) > 0
            if hits.any():
                return int(hits.argmax()), 'success'
        return 0, 'default'

    def _eval_passes(self):
        return [
            dict(name='random', env=self.eval_env_random, options=None,
                 suffix='', video_key='video_0'),
            dict(name='fixed', env=self.eval_env_fixed, options=None,
                 suffix='_fixed', video_key='video_fixed'),
        ]

    def evaluate(self, policy_fn, state, key, log=True):
        """Run both evaluation passes and return their metrics."""
        passes = self._eval_passes()
        dct = {}
        for eval_pass in passes:
            key, pass_key = jax.random.split(key)
            pass_dct = self._evaluate_once(policy_fn, state, pass_key, eval_pass)
            dct.update({f'{k}{eval_pass["suffix"]}': v for k, v in pass_dct.items()})
        if len(passes) > 1 and 'eval/success_rate' in dct:
            dct['eval/success_rate_random'] = dct['eval/success_rate']
        if log:
            self.add_scalar(dct)
        return dct

    def _evaluate_once(self, policy_fn, state, key, eval_pass):
        """One evaluation episode per eval env; returns the pass's `eval/...` metrics."""
        frames = []
        env = eval_pass['env']
        select_video = self.cfg.record_eval_videos and self.cfg.n_eval_envs > 1
        obs, _ = env.reset(options=eval_pass['options'])
        if self.cfg.record_eval_videos:
            frames.append(self._render_eval_frame(env, select_video))

        rewards, dones, metric_steps = [], [], []
        term = np.array([False] * self.cfg.n_eval_envs)

        policy_aux = {}

        while not term.all():
            key, r = jax.random.split(key)
            current_t = (elapsed_steps(env) % self.algo.horizon).astype(np.int32)
            policy_aux = {**policy_aux, 't_in_segment': current_t}

            action = policy_fn(state, obs, r, **policy_aux)
            action, policy_aux = action if isinstance(action, tuple) else (action, {})
            action = jax.device_get(action).astype(np.float32)
            obs, rew, terminated, truncated, info = env.step(action)
            metric_steps.append(
                {k: np.asarray(v, dtype=np.float64)
                 for k, v in info.items() if k.startswith('debug/')}
            )
            if self.cfg.record_eval_videos:
                frames.append(self._render_eval_frame(env, select_video))

            done = terminated | truncated
            dones.append(done)
            rewards.append(rew)

            term = term | done

        dones = np.array(dones).T
        rewards = np.array(rewards).T

        dead_idx = dones.argmax(axis=1) + (~dones.any(axis=1)) * dones.shape[1] + 1
        rewards = np.where(np.arange(rewards.shape[1]) < dead_idx[:, None], rewards, 0)
        returns = rewards.sum(axis=1)
        dct = {'eval/ep_returns': returns.mean(), 'eval/ep_lens': dead_idx.mean(),
               'eval/ep_return_min': returns.min(), 'eval/ep_return_max': returns.max()}
        dct.update(self._reduce_eval_metrics(metric_steps, dead_idx))
        aliases = {'eval/debug/any_success': 'eval/success_rate',
                   'eval/debug/dense_reward': 'eval/ep_returns_dense',
                   'eval/debug/sparse_reward': 'eval/ep_returns_sparse'}
        for key, alias in aliases.items():
            if key in dct:
                dct[alias] = dct[key]
        if self.cfg.record_eval_videos:
            frames = np.array(frames)
            label = eval_pass['name']
            suffix = f'_{label}' if label else ''
            if select_video:
                env_idx, reason = self._select_video_env(metric_steps, dead_idx)
                logger.info(
                    f'Logging {label + " " if label else ""}eval video of env '
                    f'{env_idx} ({reason}).')
                frames = frames[:dead_idx[env_idx], env_idx]
                suffix += f'_{reason}'
            else:
                frames = frames[:dead_idx[0]]
            self.save_videos(frames, suffix=suffix, wandb_key=eval_pass['video_key'])
        return dct

    def _video_fps(self):
        """`eval_video_fps`, or the env's own control rate when it is null."""
        fps = getattr(self.cfg, 'eval_video_fps', None)
        if fps:
            return int(fps)
        return self.eval_env.metadata.get('render_fps', 30)

    def save_videos(self, frames, suffix='', wandb_key='video_0'):
        video_folder = op.join(self.output_dir, 'videos')
        os.makedirs(video_folder, exist_ok=True)
        video_path = op.join(video_folder, f'step_{self.step}{suffix}.mp4')
        width, height = self._video_size(frames[0])
        fps = self._video_fps()
        video_writer = cv2.VideoWriter(
            video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        for frame in frames:
            frame = cv2.resize(frame, (width, height))
            video_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        video_writer.release()
        if self.cfg.use_wandb:
            wandb.run.log({wandb_key: wandb.Video(video_path, format="mp4"),
                           'global_step': self.step})

    def save_checkpoint(self):
        ckpt = to_state_dict(self.state)
        try:
            self.ckptr.save(self.step, ckpt)
        except Exception as e:
            logger.error(f"Failed to save checkpoint at step {self.step}: {e}")
            time.sleep(2)
            try:
                self.ckptr.save(self.step, ckpt)
            except Exception as e:
                logger.error(f"Retry failed to save checkpoint at step {self.step}: {e}")
        if not self.cfg.get('save_buffers', True):
            return
        os.makedirs(op.join(self.output_dir, 'buffers'), exist_ok=True)
        try:
            self.algo.save_buffer(self.output_dir, self.step)
        except Exception as e:
            logger.error(f"Failed to save replay buffer at step {self.step}: {e}")
            time.sleep(2)
            try:
                self.algo.save_buffer(self.output_dir, self.step)
            except Exception as e:
                logger.error(f"Retry failed to save replay buffer at step {self.step}: {e}")

    def get_output_dir(self):
        identifier = output_dir = (self.cfg.get('output_dir', None)
                                   or self.get_model_identifier())
        num = 1
        while os.path.exists(output_dir):
            output_dir = f"{identifier}-{num}"
            num += 1
        return output_dir

    def add_scalar(self, dct: dict):
        for tag, value in dct.items():
            self.logger.add_scalar(tag, value, global_step=self.step)
        self.logger.flush()

    def setup_wandb(self):
        tag = getattr(self.cfg, "wandb_tag", None)
        tags = [tag] if tag else None
        run_name = getattr(self.cfg, "wandb_run_name", None) or None
        entity = getattr(self.cfg, "wandb_entity", None)
        # sync_tensorboard mirrors the TensorBoard scalars to wandb.
        wandb.init(project=self.cfg.wandb_project_name, entity=entity, sync_tensorboard=True, tags=tags, name=run_name)
        project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        wandb.run.log_code(project_folder)
        wandb.config.update(OmegaConf.to_container(
            self.cfg, resolve=True, throw_on_missing=True))
        wandb.config.update({'log_dir': self.output_dir})

    @staticmethod
    def get_ckpt_manager(folder):
        class StandardLogger:
            def log_entry(self, msg, *args, **kwargs):
                step, dir = msg['step'], msg['directory']
                logger.info(f'Saved ckpt for step={step} to {dir}')
        folder = op.abspath(folder)
        return ocp.CheckpointManager(folder, ocp.Checkpointer(ocp.PyTreeCheckpointHandler()),
                                     logger=StandardLogger(),
                                     options=ocp.CheckpointManagerOptions(step_prefix='step',
                                                                          step_format_fixed_length=7,
                                                                          enable_async_checkpointing=True))

    def write_file_contents(self, target_base_dir):
        """Write the resolved config and a zip of the source code to the run directory."""
        assert op.isdir(target_base_dir)

        fpath = op.relpath(op.join(target_base_dir, 'combined.yaml'))
        with open(fpath, 'w') as f:
            f.write(yaml.dump(OmegaConf.to_container(
                self.cfg, resolve=True, throw_on_missing=True)))
        logger.info('Written %s' % fpath)

        target_path = op.relpath(target_base_dir + '/src.zip')
        source_path = op.relpath(op.dirname(__file__) + '/../')
        def filter_(x): return x.endswith('.py') or x.endswith('.yaml')  # noqa
        with zipfile.ZipFile(target_path, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for root, dirs, files in os.walk(source_path):
                for file_or_dir in files + dirs:
                    full_path = op.join(root, file_or_dir)
                    if op.isfile(full_path) and filter_(full_path):
                        zip_file.write(
                            op.join(root, file_or_dir),
                            op.relpath(op.join(root, file_or_dir),
                                       op.join(source_path, op.pardir)))
        logger.info('Written source folder to %s' % op.relpath(target_path))

    def get_model_identifier(self):
        algo_config = OmegaConf.to_container(self.cfg.algo, resolve=True)
        algo_config['seed'] = self.cfg.seed
        algo = get_class(self.cfg.algo._target_).__name__
        return os.path.join('outputs', self.cfg.env_name, algo.title(), hash_config(algo_config))
