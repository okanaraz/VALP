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
import gymnasium as gym
from gymnasium.vector.vector_env import AutoresetMode
import glob
from hrl.utils import accumulate_metrics
from hrl.utils.vec_env import elapsed_steps as vec_elapsed_steps, episode_limit, render_members
from gymnasium import Env
from hrl.algo.common import Algorithm
import zipfile
import time
import coloredlogs
from functools import partial
import cv2
from hrl.utils.misc import pusht_env_kwargs, register_pusht_envs
from gymnasium.spaces import Dict


logger = logging.getLogger(__name__)
class OffPolicyTrainer:
    def __init__(self, algo: Algorithm, cfg: OmegaConf, env: Optional[Env]=None, eval_env: Optional[Env]=None, verbose=1):
        self.algo = algo
        self.cfg = cfg
        register_pusht_envs()
        if env is None:
            env = gym.make_vec(cfg.env_name, num_envs=cfg.n_train_envs,
                               vectorization_mode="sync", **pusht_env_kwargs(cfg),
                               vector_kwargs={'autoreset_mode': AutoresetMode.DISABLED})
        self.env = env
        if eval_env is None:
            eval_env = gym.make_vec(cfg.env_name, num_envs=cfg.n_eval_envs,
                                    vectorization_mode="sync", render_mode='rgb_array',
                                    **pusht_env_kwargs(cfg))
        self.eval_env = eval_env
        self.verbose = verbose

    def setup_train(self, resume_path: Optional[str] = None):
        if resume_path is not None:
            self.output_dir = resume_path
        else:
            self.output_dir = self.get_output_dir()
            os.makedirs(self.output_dir, exist_ok=True)
            # Write source code to output dir
            self.write_file_contents(self.output_dir)

        self.ep_tracker = EpisodeTracker(self.cfg.n_train_envs)
        if self.cfg.save_every_n_step > 0:
            folder = op.join(self.output_dir, 'checkpoints')
            self.ckptr = self.get_ckpt_manager(
                folder, max_to_keep=self.cfg.get("keep_checkpoints", None))

        if self.cfg.use_wandb:
            self.setup_wandb()
        self.logger = SummaryWriter(self.output_dir)

        # Log messages to file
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
        # Set when a resumed run finds no saved buffers to load.
        refill_buffers = False

        def post_step(key, force_log=False):
            nonlocal update_metrics
            # Evaluate
            if self.cfg.eval_every_n_step > 0 and (self.step) % self.cfg.eval_every_n_step == 0:
                key, eval_key = jax.random.split(key)
                self.evaluate(policy_eval, self.state, eval_key, log=True)

            # Log
            if force_log or (self.cfg.log_every_n_step > 0 and self.step % self.cfg.log_every_n_step == 0):
                train_env_dct = self.ep_tracker.reset()
                self.add_scalar({f'train/{k}': v for k, v in train_env_dct.items()})
                if len(update_metrics) > 0:
                    self.add_scalar(accumulate_metrics(update_metrics))
                update_metrics = []

            # Save checkpoint
            if self.cfg.save_every_n_step > 0 and self.step % self.cfg.save_every_n_step == 0:
                self.save_checkpoint()

        # Initialize model and optimizer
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
                resume_step = max(ckpts) if len(ckpts) > 0 else None
            try:
                self.algo.load_buffer(resume_path, resume_step)
            except FileNotFoundError as e:
                # Resume from the weights alone; the buffers are refilled below.
                logger.warning("Resuming without replay buffers (%s): refilling them with "
                               "%d warm-up steps of random actions", e, self.cfg.warmup_steps)
                refill_buffers = True
            state_dict = self.ckptr.restore(resume_step)
            self.state = self.algo.init_train_state(self.cfg)
            self.state = from_state_dict(self.state, state_dict)
            self.step = resume_step

        # Evaluation of the untrained policy.
        if self.step == 0 and self.cfg.eval_every_n_step > 0:
            key, eval_key = jax.random.split(key)
            self.evaluate(policy_eval, self.state, eval_key, log=True)

        if self.step < self.cfg.warmup_steps:
            obs, self.step, ep_tracker_return = self.algo.warmup(self.cfg, self.env)
            self.ep_tracker.initialize(ep_tracker_return)
            logger.info('Warmup done.')
        elif refill_buffers:
            # Random-action collection; the step counter stays where it was.
            _, _, ep_tracker_return = self.algo.warmup(self.cfg, self.env)
            self.ep_tracker.initialize(ep_tracker_return)
            logger.info('Replay buffers refilled.')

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

            # Sample
            for _ in range(self.cfg.sample_per_iteration):
                sample_key, r = jax.random.split(sample_key)
                obs, policy_aux, ep_tracker_return = self.algo.sample(self.cfg, self.env, policy_fn, self.state, obs, r, policy_aux)
                self.ep_tracker.step(ep_tracker_return)

            # Update
            for _ in range(self.cfg.update_per_iteration):
                update_key, r = jax.random.split(update_key)
                self.state, _update_metrics = self.algo.update_logic(self.cfg,update_fn,self.state,r, self.step)
                if _update_metrics:
                    update_metrics.append(_update_metrics)

            # Post step (eval, log, save)
            post_step(post_key)

            # Advance step: every one of the sample_per_iteration vector steps is n_train_envs env steps
            env_steps = self.cfg.n_train_envs * self.cfg.sample_per_iteration
            self.step += env_steps
            pbar.update(env_steps)

        # Finish training
        post_step(key, force_log=True)
        if self.cfg.save_every_n_step > 0:
            self.ckptr.wait_until_finished()
        if self.cfg.use_wandb:
            wandb.finish()
        pbar.close()

    def _reduce_eval_debug(self, debug_steps, dead_idx):
        """Reduce the per-step ``debug/`` env diagnostics of an eval rollout as
        :class:`EpisodeTracker` does in training, masking the steps past each env's
        first ``done``, then average across the eval envs."""
        if not debug_steps or not debug_steps[0]:
            return {}
        n_steps = len(debug_steps)
        # dead_idx counts the steps up to and including the first done, and is
        # n_steps + 1 for an env that never finished.
        lengths = np.minimum(dead_idx, n_steps)
        alive = np.arange(n_steps)[:, None] < dead_idx[None, :]  # [T, n_envs]

        metrics = {}
        for key in debug_steps[0]:
            values = np.stack([step[key] for step in debug_steps])  # [T, n_envs]
            reducer = EpisodeTracker.reducer_for(key)
            if reducer == 'min':
                per_env = np.where(alive, values, np.inf).min(axis=0)
            elif reducer == 'max':
                per_env = np.where(alive, values, -np.inf).max(axis=0)
            elif reducer == 'mean':
                per_env = np.where(alive, values, 0.0).sum(axis=0) / np.maximum(lengths, 1)
            else:
                per_env = np.where(alive, values, 0.0).sum(axis=0)
            finite = per_env[np.isfinite(per_env)]
            if finite.size:
                metrics[f'eval/{key}'] = float(finite.mean())
        return metrics

    def _video_size(self, frame):
        """``(width, height)`` of the eval videos: ``frame`` shrunk by an integer factor
        until its longest side fits ``cfg.eval_video_max_size``."""
        max_side = int(getattr(self.cfg, 'eval_video_max_size', None) or 120)
        height, width = frame.shape[:2]
        max_sz = max(height, width)
        resize_factor = 1 if max_sz <= max_side else 1 / (max_sz // max_side)
        return int(width * resize_factor), int(height * resize_factor)

    def _video_stride(self, env):
        """Env steps between two captured eval frames, so that a full episode yields at
        most ``cfg.eval_video_max_frames`` frames (1 when that is null)."""
        max_frames = getattr(self.cfg, 'eval_video_max_frames', None)
        limit = episode_limit(env) if max_frames else None
        if limit is None:
            return 1
        return max(1, -(-int(limit) // int(max_frames)))

    def _render_eval_frame(self, env, render_all):
        """Render every eval env (stacked on axis 0) or just the first one."""
        frame = render_members(env, first_only=not render_all)
        if not isinstance(frame, (tuple, list)):
            return cv2.resize(frame, self._video_size(frame))
        size = self._video_size(frame[0])
        return np.stack([cv2.resize(f, size) for f in frame])

    def _select_video_env(self, debug_steps, dead_idx):
        """The eval env whose rollout is logged, a successful one if any, and why."""
        key = 'debug/any_success'
        if not debug_steps or key not in debug_steps[0]:
            return 0, 'default'
        n_steps = len(debug_steps)
        alive = np.arange(n_steps)[:, None] < dead_idx[None, :]  # [T, n_envs]
        values = np.stack([step[key] for step in debug_steps])  # [T, n_envs]
        hits = np.where(alive, values, 0.0).max(axis=0) > 0
        if hits.any():
            return int(hits.argmax()), 'success'
        return 0, 'default'

    def evaluate(self, policy_fn, state, key, log=True):
        """Roll the agent out once on every eval env and return the ``eval/...`` metrics."""
        key = jax.random.split(key)[1]
        frames = []
        env = self.eval_env
        select_video = self.cfg.record_eval_videos and self.cfg.n_eval_envs > 1
        # Frame `t` is the one after step `t * stride`, frame 0 the reset.
        stride = self._video_stride(env) if self.cfg.record_eval_videos else 1
        obs, _ = env.reset()
        if self.cfg.record_eval_videos:
            frames.append(self._render_eval_frame(env, select_video))

        rewards, dones, debug_steps = [], [], []
        term = np.array([False] * self.cfg.n_eval_envs)

        policy_aux = {}

        while not term.all():
            key, r = jax.random.split(key)
            # Where each env is inside its current high-level segment.
            elapsed_steps = vec_elapsed_steps(env)
            current_t = (elapsed_steps % self.algo.horizon).astype(np.int32)
            policy_aux = {**policy_aux, 't_in_segment': current_t}

            action = policy_fn(state, obs, r, **policy_aux)
            action, policy_aux = action if isinstance(action, tuple) else (action, {})
            action = jax.device_get(action).astype(np.float32)
            obs, rew, terminated, truncated, info = env.step(action)
            debug_steps.append(
                {k: np.asarray(v, dtype=np.float64)
                 for k, v in info.items() if k.startswith('debug/')}
            )
            if self.cfg.record_eval_videos and (len(debug_steps) % stride == 0):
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
        dct.update(self._reduce_eval_debug(debug_steps, dead_idx))
        aliases = {'eval/debug/any_success': 'eval/success_rate',
                   'eval/debug/dense_reward': 'eval/ep_returns_dense',
                   'eval/debug/sparse_reward': 'eval/ep_returns_sparse'}
        for k, alias in aliases.items():
            if k in dct:
                dct[alias] = dct[k]
        if self.cfg.record_eval_videos:
            frames = np.array(frames)
            # The frames of steps before each env's first done.
            n_frames = (dead_idx + stride - 1) // stride
            suffix = ''
            if select_video:
                env_idx, reason = self._select_video_env(debug_steps, dead_idx)
                logger.info(f'Logging eval video of env {env_idx} ({reason}).')
                frames = frames[:n_frames[env_idx], env_idx]
                suffix = f'_{reason}'
            else:
                frames = frames[:n_frames[0]]
            self.save_videos(frames, suffix=suffix)
        if log:
            self.add_scalar(dct)
        return dct

    def save_videos(self, frames, suffix=''):
        video_folder = op.join(self.output_dir, 'videos')
        os.makedirs(video_folder, exist_ok=True)
        video_path = op.join(video_folder, f'step_{self.step}{suffix}.mp4')
        width, height = self._video_size(frames[0])
        fps = self.eval_env.metadata.get('render_fps', 30)
        video_writer = cv2.VideoWriter(
            video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        for frame in frames:
            frame = cv2.resize(frame, (width, height))
            video_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        video_writer.release()
        if self.cfg.use_wandb:
            wandb.run.log({'video_0': wandb.Video(video_path, format="mp4"),
                           'global_step': self.step})

    def save_checkpoint(self):
        ckpt = to_state_dict(self.state)
        try:
            self.ckptr.save(self.step, ckpt)
        except Exception as e:
            logger.error(f"Failed to save checkpoint at step {self.step}: {e}")
            time.sleep(2)  # Wait a bit before retrying
            try:
                self.ckptr.save(self.step, ckpt)
            except Exception as e:
                logger.error(f"Retry failed to save checkpoint at step {self.step}: {e}")
        if not self.cfg.get("save_buffers", True):
            return
        os.makedirs(op.join(self.output_dir, 'buffers'), exist_ok=True)
        try:
            self.algo.save_buffer(self.output_dir, self.step)
        except Exception as e:
            logger.error(f"Failed to save replay buffer at step {self.step}: {e}")
            time.sleep(2)  # Wait a bit before retrying
            try:
                self.algo.save_buffer(self.output_dir, self.step)
            except Exception as e:
                logger.error(f"Retry failed to save replay buffer at step {self.step}: {e}")

    def get_output_dir(self):
        # An explicit `output_dir` wins over the hash path.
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
        # TensorBoard scalars are mirrored to wandb.
        entity = getattr(self.cfg, "wandb_entity", None)
        wandb.init(project=self.cfg.wandb_project_name, entity=entity, sync_tensorboard=True, tags=tags,name=run_name)

        # log code
        fp = os.path.abspath(__file__)
        folder = os.path.dirname(fp)
        project_folder = os.path.dirname(folder)
        wandb.run.log_code(project_folder)
        # log hypm
        wandb.config.update(OmegaConf.to_container(
            self.cfg, resolve=True, throw_on_missing=True))
        wandb.config.update({'log_dir': self.output_dir})

    @staticmethod
    def get_ckpt_manager(folder, max_to_keep=None):
        class StandardLogger:
            def log_entry(self, msg, *args, **kwargs):
                step, dir = msg['step'], msg['directory']
                logger.info(f'Saved ckpt for step={step} to {dir}')
        folder = op.abspath(folder)
        return ocp.CheckpointManager(folder, ocp.Checkpointer(ocp.PyTreeCheckpointHandler()),
                                     logger=StandardLogger(),
                                     options=ocp.CheckpointManagerOptions(step_prefix='step',
                                                                          step_format_fixed_length=7,
                                                                          max_to_keep=max_to_keep,
                                                                          enable_async_checkpointing=True))

    def write_file_contents(self, target_base_dir):
        """Write the run's config and source code to the run directory."""
        assert op.isdir(target_base_dir)

        # write combined config yaml
        fpath = op.relpath(op.join(target_base_dir, 'combined.yaml'))
        with open(fpath, 'w') as f:
            f.write(yaml.dump(OmegaConf.to_container(
                self.cfg, resolve=True, throw_on_missing=True)))
        logger.info('Written %s' % fpath)

        # Copy source folder contents over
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
