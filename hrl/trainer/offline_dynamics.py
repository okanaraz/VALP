"""Offline pretraining of the state-space dynamics model (``scripts/pretrain_dynamics.py``).

The run directory is laid out as :class:`OffPolicyTrainer`'s; one step is one
gradient update on a fixed dataset.
"""

import glob
import importlib
import logging
import os
import os.path as op
import time

import coloredlogs
import jax
import numpy as np
import wandb
from flax.serialization import from_state_dict, to_state_dict
from hydra.utils import get_class
from omegaconf import OmegaConf
from tensorboardX import SummaryWriter
from tqdm import tqdm

from hrl.algo.state_dynamics import StateDynamics
from hrl.utils.misc import accumulate_metrics, hash_config
from hrl.utils.state_dataset import Windows, normalizer_stats
from .off_policy import OffPolicyTrainer

logger = logging.getLogger(__name__)

#: ``dataset.format`` -> the module reading it. One with IMAGE_OBSERVATIONS is trained
#: by OfflineJEPATrainer.
DATASET_FORMATS = {
    "dinowm_pusht": "hrl.utils.pusht_dataset",
    "dinowm_pusht_images": "hrl.utils.pusht_image_dataset",
}
#: The format of a ``dataset`` section without a ``format`` key
#: (configs/dataset/pusht_noise.yaml).
DEFAULT_DATASET_FORMAT = "dinowm_pusht"


def dataset_module(dataset_cfg):
    """The module that reads the dataset ``dataset_cfg`` describes."""
    fmt = dataset_cfg.get("format", DEFAULT_DATASET_FORMAT)
    if fmt not in DATASET_FORMATS:
        raise ValueError(f"dataset.format must be one of {sorted(DATASET_FORMATS)}, got {fmt!r}")
    return importlib.import_module(DATASET_FORMATS[fmt])


class OfflineDynamicsTrainer:
    def __init__(self, algo: StateDynamics, cfg, verbose=1):
        self.algo = algo
        self.cfg = cfg
        self.verbose = verbose
        self.frameskip = int(cfg.dataset.frameskip)
        horizon = algo.rollout_horizon

        # Loaded here so a wrong dataset.path fails before a run directory exists.
        self.data = dataset_module(cfg.dataset)
        self.train_episodes, self.val_episodes, self.data_checks = self.data.load(
            cfg.dataset, seed=cfg.seed)
        # Training statistics only, so validation stays held out.
        self.normalizer = normalizer_stats(self.train_episodes, self.frameskip)
        self.train_windows = Windows.create(self.train_episodes, horizon, self.frameskip)

        self.eval_horizons = sorted({int(h) for h in cfg.eval_horizons})
        if self.eval_horizons[0] < 1:
            raise ValueError(f"eval_horizons must be >= 1, got {list(cfg.eval_horizons)}")
        # One fixed draw of validation windows.
        self.eval_horizon = max(self.eval_horizons[-1], horizon)
        val_windows = Windows.create(self.val_episodes, self.eval_horizon, self.frameskip)
        n_val = int(val_windows.starts.shape[0])
        chosen = np.sort(np.random.default_rng(cfg.seed).choice(
            n_val, size=min(int(cfg.n_eval_windows), n_val), replace=False))
        self.eval_states, self.eval_actions = val_windows.gather(val_windows.starts[chosen])
        self._rollout = jax.jit(algo.rollout)
        self._last_eval_step = None
        self._last_saved_step = None

    def setup_train(self, resume_path=None):
        if resume_path is not None:
            self.output_dir = resume_path
        else:
            self.output_dir = self.get_output_dir()
            os.makedirs(self.output_dir, exist_ok=True)
            OffPolicyTrainer.write_file_contents(self, self.output_dir)
        self.ckptr = OffPolicyTrainer.get_ckpt_manager(op.join(self.output_dir, "checkpoints"))
        if self.cfg.use_wandb:
            OffPolicyTrainer.setup_wandb(self)
        self.writer = SummaryWriter(self.output_dir)

        if self.verbose:
            coloredlogs.install(
                datefmt="%d/%m %H:%M:%S.%f",
                fmt="%(asctime)s %(levelname)s %(message)s",
                level="INFO",
            )
            root_logger = logging.getLogger()
            num = 1
            msg_file = op.join(self.output_dir, "messages.log")
            while op.exists(msg_file):
                msg_file = op.join(self.output_dir, f"messages_{num}.log")
                num += 1
            file_handler = logging.FileHandler(msg_file)
            file_handler.setFormatter(root_logger.handlers[0].formatter)
            for handler in root_logger.handlers[1:]:  # all except stdout
                root_logger.removeHandler(handler)
            root_logger.addHandler(file_handler)

    def log_data_summary(self):
        for name, episodes in (("train", self.train_episodes), ("val", self.val_episodes)):
            n = episodes.lengths
            logger.info(
                "%s: %d episodes, %d steps (length %d-%d, mean %.0f); %s", name, len(n),
                n.sum(), n.min(), n.max(), n.mean(), self.data.describe(episodes))
        logger.info(
            "%d training windows of %d model steps x frameskip %d; %d validation windows "
            "of %d", self.train_windows.starts.shape[0], self.algo.rollout_horizon,
            self.frameskip, self.eval_states.shape[0], self.eval_horizon)
        self.data.log_checks(self.data_checks)

    def train(self, resume_path=None, resume_step=None):
        self.setup_train(resume_path)
        self.log_data_summary()
        self.state = self.init_state()
        self.step = 0
        if resume_path is not None:
            if resume_step is None:
                steps = [int(op.basename(p)[len("step_"):])
                         for p in glob.glob(op.join(resume_path, "checkpoints", "step_*"))]
                if not steps:
                    raise ValueError(f"No checkpoints found in {op.join(resume_path, 'checkpoints')}")
                resume_step = max(steps)
            self.state = from_state_dict(self.state, self.ckptr.restore(resume_step))
            self.step = self._last_saved_step = int(resume_step)

        train_step = self.make_train_step()

        # Evaluation of the untrained model.
        if self.step == 0:
            self.evaluate()

        metrics = []
        pbar = tqdm(total=self.cfg.total_steps, initial=self.step, desc="Steps",
                    position=0, leave=True)
        while self.step < self.cfg.total_steps:
            self.state, info = train_step(self.state, self.step)
            metrics.append(info)
            self.step += 1
            pbar.update(1)
            metrics = self.post_step(metrics)

        self.post_step(metrics, force=True)
        self.ckptr.wait_until_finished()
        if self.cfg.use_wandb:
            wandb.finish()
        pbar.close()

    def init_state(self):
        """The untrained model's train state."""
        return self.algo.init_train_state(self.cfg.seed, self.normalizer)

    def make_train_step(self):
        """``train_step(state, step) -> (state, info)``, one gradient update."""
        base_key = jax.random.PRNGKey(self.cfg.seed)
        batch_size = int(self.cfg.batch_size)

        @jax.jit
        def train_step(state, windows, step):
            # Keyed by the step, so a resumed run draws the batches it would have.
            states, actions = windows.sample(jax.random.fold_in(base_key, step), batch_size)
            return self.algo.update(state, states, actions)

        return lambda state, step: train_step(state, self.train_windows, step)

    def post_step(self, metrics, force=False):
        def due(every):
            return force or (every > 0 and self.step % every == 0)

        if metrics and due(self.cfg.log_every_n_step):
            self.add_scalar({f"train/{k}": v
                             for k, v in accumulate_metrics(jax.device_get(metrics)).items()})
            metrics = []
        if due(self.cfg.eval_every_n_step):
            self.evaluate()
        if due(self.cfg.save_every_n_step):
            self.save_checkpoint()
        return metrics

    def evaluate(self):
        """Score open-loop rollouts on the fixed validation windows."""
        if self.step == self._last_eval_step:
            return
        self._last_eval_step = self.step
        variables = self.state.variables
        horizon = self.algo.rollout_horizon
        pred = self._rollout(variables, self.eval_states[:, 0], self.eval_actions)
        # The training objective on held-out windows, comparable with train/loss.
        loss, per_step = self.algo.rollout_loss(
            pred[:, :horizon], self.eval_states[:, 1:horizon + 1],
            variables["normalizer"]["d_std"])
        dct = {"val/loss": loss}
        dct.update({f"val/loss_step{k + 1}": v for k, v in enumerate(per_step)})
        x0, target, pred = jax.device_get(
            (self.eval_states[:, 0], self.eval_states[:, 1:], pred))
        errors = self.data.rollout_metrics(x0, target, pred, self.eval_horizons)
        dct.update({f"val/{k}": v for k, v in errors.items()})
        self.add_scalar(dct)

        parts = [f"step {self.step} | val loss {float(loss):.4f}"]
        parts += [self.data.eval_summary(errors, h) for h in self.eval_horizons]
        logger.info(" | ".join(parts))


    def save_checkpoint(self):
        if self.step == self._last_saved_step:
            return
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
                return
        self._last_saved_step = self.step

    def add_scalar(self, dct: dict):
        for tag, value in dct.items():
            self.writer.add_scalar(tag, float(value), global_step=self.step)
        self.writer.flush()

    def get_output_dir(self):
        # An explicit `output_dir` wins over the hash path.
        identifier = output_dir = (self.cfg.get('output_dir', None)
                                   or self.get_model_identifier())
        num = 1
        while os.path.exists(output_dir):
            output_dir = f"{identifier}-{num}"
            num += 1
        return output_dir

    def get_model_identifier(self):
        run_config = OmegaConf.to_container(self.cfg.dynamics, resolve=True)
        run_config["dataset"] = OmegaConf.to_container(self.cfg.dataset, resolve=True)
        for key in getattr(self.data, "UNHASHED_KEYS", ()):
            run_config["dataset"].pop(key, None)
        run_config["seed"] = self.cfg.seed
        model = get_class(self.cfg.dynamics._target_).__name__
        return op.join("outputs", self.cfg.dataset.name, model.title(), hash_config(run_config))
