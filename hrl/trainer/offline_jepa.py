"""Offline pretraining of the JEPA world model on image episodes
(``scripts/pretrain_dynamics.py --config-name pretrain_jepa``).

:class:`OfflineDynamicsTrainer` with frames. Batches are assembled on the host from
the frame cache, a few steps ahead in background threads. Evaluation, on a fixed
draw of validation windows, logs the prediction loss, the H-step latent error over
the targets' variance (``val/latent_nmse_hH``, beside that of predicting no change),
collapse diagnostics of the embeddings, and a linear probe from the target embedding
to the 8 state features (``val/probe/...``), also applied to the predicted latents
(``val/probe_rollout/...``) and to the true future embeddings
(``val/probe_encoded/...``).
"""

import logging
from concurrent.futures import ThreadPoolExecutor

import jax
import numpy as np

from hrl.algo.jepa_dynamics import (
    NORMALIZER_KEYS, JEPADynamics, LinearProbe, effective_rank)
from hrl.utils.pusht_image_dataset import ImageWindows, stack_frames
from hrl.utils.state_dataset import normalizer_stats
from .offline_dynamics import OfflineDynamicsTrainer, dataset_module

logger = logging.getLogger(__name__)

#: A target-embedding dimension whose std is below this counts as dead.
DEAD_STD = 0.1


class Prefetcher:
    """``fn(step)`` computed ``depth`` steps ahead in worker threads."""

    def __init__(self, fn, depth=2, workers=2):
        self.fn = fn
        self.depth = int(depth)
        self.pool = ThreadPoolExecutor(max(1, int(workers)))
        self.futures = {}

    def get(self, step):
        for s in range(step, step + self.depth + 1):
            if s not in self.futures:
                self.futures[s] = self.pool.submit(self.fn, s)
        for s in [s for s in self.futures if s < step]:
            self.futures.pop(s).cancel()
        return self.futures.pop(step).result()


class OfflineJEPATrainer(OfflineDynamicsTrainer):
    def __init__(self, algo: JEPADynamics, cfg, verbose=1):
        self.algo = algo
        self.cfg = cfg
        self.verbose = verbose
        self.frameskip = int(cfg.dataset.frameskip)
        self.frame_stack = int(cfg.dataset.frame_stack)
        horizon = algo.rollout_horizon

        # Loaded here so a wrong dataset.path fails before a run directory exists.
        self.data = dataset_module(cfg.dataset)
        (self.train_episodes, train_frames), (self.val_episodes, val_frames), \
            self.data_checks = self.data.load(cfg.dataset, seed=cfg.seed)
        # The action statistics, from training data only.
        stats = normalizer_stats(self.train_episodes, self.frameskip)
        self.normalizer = {name: stats[name] for name in NORMALIZER_KEYS}
        self.train_windows = ImageWindows.create(
            self.train_episodes, train_frames, horizon, self.frameskip, self.frame_stack)
        self.obs_shape = tuple(train_frames.shape[1:3]) + (3 * self.frame_stack,)

        self.eval_horizons = sorted({int(h) for h in cfg.eval_horizons})
        if self.eval_horizons[0] < 1:
            raise ValueError(f"eval_horizons must be >= 1, got {list(cfg.eval_horizons)}")
        self.eval_horizon = max(self.eval_horizons[-1], horizon)
        val_windows = ImageWindows.create(
            self.val_episodes, val_frames, self.eval_horizon, self.frameskip, self.frame_stack)
        n_val = len(val_windows.starts)
        chosen = np.sort(np.random.default_rng(cfg.seed).choice(
            n_val, size=min(int(cfg.n_eval_windows), n_val), replace=False))
        self.eval_span, self.eval_actions, self.eval_features = val_windows.gather(
            val_windows.starts[chosen])

        # The probe's frames: a fixed draw of single steps from each split.
        self.probe_train = ImageWindows.create(
            self.train_episodes, train_frames, 0, 1, self.frame_stack)
        self.probe_val = ImageWindows.create(
            self.val_episodes, val_frames, 0, 1, self.frame_stack)
        rng = np.random.default_rng(cfg.seed + 1)
        self.probe_train_rows = np.sort(rng.choice(
            len(self.probe_train.starts),
            size=min(int(cfg.n_probe_train), len(self.probe_train.starts)), replace=False))
        self.probe_val_rows = np.sort(rng.choice(
            len(self.probe_val.starts),
            size=min(int(cfg.n_probe_val), len(self.probe_val.starts)), replace=False))

        stack = self.frame_stack
        eval_horizon, frameskip = self.eval_horizon, self.frameskip

        @jax.jit
        def eval_chunk(variables, target_encoder, span, actions):
            frames = stack_frames(span, eval_horizon, frameskip, stack)
            z0 = algo.encode(variables["encoder"], frames[:, 0])
            pred = algo.rollout(variables["predictor"], z0, actions)
            return z0, algo.encode(target_encoder, frames), pred

        @jax.jit
        def encode_stacks(encoder, span):
            return algo.encode(encoder, stack_frames(span, 0, 1, stack))[:, 0]

        self._eval_chunk = eval_chunk
        self._encode_stacks = encode_stacks
        self._last_eval_step = None
        self._last_saved_step = None

    def init_state(self):
        state_stats = None
        if self.algo.state_weight > 0:
            # The state features' statistics, from training data only.
            features = self.train_episodes.features
            state_stats = {"f_mean": features.mean(0), "f_std": features.std(0) + 1e-6}
        return self.algo.init_train_state(self.cfg.seed, self.obs_shape, self.normalizer,
                                          state_stats)

    def make_train_step(self):
        algo = self.algo
        horizon, frameskip, stack = algo.rollout_horizon, self.frameskip, self.frame_stack
        seed, batch_size = int(self.cfg.seed), int(self.cfg.batch_size)

        @jax.jit
        def update(state, span, actions, features):
            return algo.update(state, stack_frames(span, horizon, frameskip, stack), actions,
                               features)

        def sample(step):
            span, actions, features = self.train_windows.sample(
                np.random.default_rng([seed, step]), batch_size)
            return jax.device_put((span, actions, features))

        prefetcher = Prefetcher(sample, depth=self.cfg.get("prefetch", 2))

        def train_step(state, step):
            span, actions, features = prefetcher.get(step)
            return update(state, span, actions, features)

        return train_step

    def log_data_summary(self):
        for name, episodes in (("train", self.train_episodes), ("val", self.val_episodes)):
            n = episodes.lengths
            logger.info(
                "%s: %d episodes, %d steps (length %d-%d, mean %.0f); %s", name, len(n),
                n.sum(), n.min(), n.max(), n.mean(), self.data.describe(episodes))
        logger.info(
            "%d training windows of %d model steps x frameskip %d, inputs %s (%d-frame "
            "stacks); %d validation windows of %d; probe fit on %d training steps, scored "
            "on %d validation steps", len(self.train_windows.starts), self.algo.rollout_horizon,
            self.frameskip, "x".join(map(str, self.obs_shape)), self.frame_stack,
            len(self.eval_actions), self.eval_horizon, len(self.probe_train_rows),
            len(self.probe_val_rows))
        self.data.log_checks(self.data_checks)

    def _encode_rows(self, encoder, windows: ImageWindows, rows):
        """Embeddings ``[N, D]`` and state features ``[N, F]`` of the steps ``windows.starts[rows]``."""
        chunk = int(self.cfg.eval_batch_size)
        z, features = [], []
        for i in range(0, len(rows), chunk):
            span, _, feat = windows.gather(windows.starts[rows[i:i + chunk]])
            z.append(np.asarray(self._encode_stacks(encoder, span)))
            features.append(feat[:, 0])
        return np.concatenate(z), np.concatenate(features)

    def evaluate(self):
        """Score open-loop latent rollouts, the embeddings and the probe on validation data."""
        if self.step == self._last_eval_step:
            return
        self._last_eval_step = self.step
        variables, target_encoder = self.state.variables, self.state.target_encoder
        chunk = int(self.cfg.eval_batch_size)
        outputs = [jax.device_get(self._eval_chunk(
            variables, target_encoder, self.eval_span[i:i + chunk], self.eval_actions[i:i + chunk]))
            for i in range(0, len(self.eval_actions), chunk)]
        z0, z_target, pred = (np.concatenate(parts) for parts in zip(*outputs))
        horizon = self.algo.rollout_horizon
        dim = z_target.shape[-1]

        loss, per_step = self.algo.prediction_loss(pred[:, :horizon], z_target[:, 1:horizon + 1])
        dct = {"val/pred_loss": loss}
        dct.update({f"val/loss_step{k + 1}": v for k, v in enumerate(per_step)})

        flat = z_target.reshape(-1, dim)
        spread = float(flat.var(0).sum())
        for h in self.eval_horizons:
            target_h = z_target[:, h]
            dct[f"val/latent_nmse_h{h}"] = np.sum(
                np.square(pred[:, h - 1] - target_h), -1).mean() / spread
            dct[f"val/latent_nmse_still_h{h}"] = np.sum(
                np.square(z_target[:, 0] - target_h), -1).mean() / spread

        std = flat.std(0)
        dct.update({
            "val/emb_std_mean": std.mean(),
            "val/emb_std_min": std.min(),
            "val/emb_dead_frac": np.mean(std < DEAD_STD),
            "val/effective_rank": effective_rank(flat),
            "val/online_effective_rank": effective_rank(z0),
            f"val/pred_effective_rank_h{self.eval_horizon}": effective_rank(pred[:, -1]),
        })

        z_fit, y_fit = self._encode_rows(target_encoder, self.probe_train, self.probe_train_rows)
        probe = LinearProbe.fit(z_fit, y_fit, ridge=float(self.cfg.probe_ridge))
        z_val, y_val = self._encode_rows(target_encoder, self.probe_val, self.probe_val_rows)
        probe_errors = self.data.probe_metrics(probe(z_val), y_val)
        dct.update({f"val/probe/{k}": v for k, v in probe_errors.items()})

        x0, target = self.eval_features[:, 0], self.eval_features[:, 1:]
        n, h_max = pred.shape[:2]
        decoded = probe(pred.reshape(-1, dim)).reshape(n, h_max, -1)
        rollout = self.data.rollout_metrics(x0, target, decoded, self.eval_horizons)
        dct.update({f"val/probe_rollout/{k}": v for k, v in rollout.items()})
        encoded = probe(z_target[:, 1:].reshape(-1, dim)).reshape(n, h_max, -1)
        floor = self.data.rollout_metrics(x0, target, encoded, self.eval_horizons)
        dct.update({f"val/probe_encoded/{k}": v for k, v in floor.items()})
        self.add_scalar(dct)

        parts = [f"step {self.step} | val pred loss {float(loss):.4f}"]
        parts += [f"h{h} nmse {dct[f'val/latent_nmse_h{h}']:.3f} (still "
                  f"{dct[f'val/latent_nmse_still_h{h}']:.3f})" for h in self.eval_horizons]
        parts.append(f"rank {dct['val/effective_rank']:.1f}/{dim}, dead "
                     f"{100 * dct['val/emb_dead_frac']:.0f}%")
        parts.append(self.data.probe_summary(probe_errors))
        parts.append("rollout " + self.data.eval_summary(rollout, self.eval_horizons[-1]))
        logger.info(" | ".join(parts))
