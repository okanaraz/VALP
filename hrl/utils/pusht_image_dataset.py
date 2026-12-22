"""DINO-WM's PushT release, read as image episodes for JEPA world-model pretraining.

The folder :mod:`hrl.utils.pusht_dataset` reads, plus one video per episode,
``obses/episode_XXX.mp4``, whose frame t shows ``states[i, t]``.

Every video is decoded once, resized to ``image_size`` (``cv2.INTER_AREA``) and
written into one uint8 ``[M, S, S, 3]`` .npy per split under ``cache_dir``, row ``i``
aligned with row ``i`` of the split's :class:`Episodes`. The trainer reads the cache
through a memmap (``in_memory`` loads it instead) and assembles each batch on the
host (:class:`ImageWindows`).

A model input is a frame stack: the ``frame_stack`` consecutive frames ending at the
step, oldest first, concatenated along channels into ``[S, S, 3 * frame_stack]``
(:func:`stack_frames`); at an episode's start the missing frames repeat its first one.
The state features are the linear probe's targets and, with ``state_weight`` /
``state_pred_weight`` > 0, those of the auxiliary state losses.
"""

import dataclasses
import json
import logging
import multiprocessing
import os
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from . import pusht_dataset
from .pusht_dataset import (  # noqa: F401  (part of this module's dataset interface)
    ACTION_DIM, ANGLE_PAIRS, FEATURE_NAMES, describe, eval_summary,
    rollout_metrics,
)
from .state_dataset import Episodes

logger = logging.getLogger(__name__)

#: Tells scripts/pretrain_dynamics.py to train the JEPA model on this dataset.
IMAGE_OBSERVATIONS = True
#: Dataset settings left out of the run-directory hash.
UNHASHED_KEYS = ("cache_dir", "decode_workers", "in_memory")
#: The release's video file of episode ``i`` of a split.
VIDEO_NAME = "episode_{:03d}.mp4"


def read_video(path, image_size: int, n_frames: int):
    """The first ``n_frames`` RGB frames of ``path``, resized: ``(frames, info)``.

    ``frames`` is uint8 ``[n_frames, S, S, 3]``. ``info`` holds the source frame
    size and how many frames the file has beyond ``n_frames``. A file with fewer
    frames than ``n_frames`` raises.
    """
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    frames, source_hw, total = [], None, 0
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        total += 1
        if len(frames) < n_frames:
            source_hw = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(rgb, (image_size, image_size),
                                     interpolation=cv2.INTER_AREA))
    capture.release()
    if total < n_frames:
        raise ValueError(f"{path} has {total} frames, its episode {n_frames} steps")
    return np.stack(frames), {"source_hw": list(source_hw), "extra_frames": total - n_frames}


def _read_video_job(job):
    return read_video(*job)


def cache_path(cache_dir: Path, split: str, image_size: int, n_episodes: int) -> Path:
    """Where the frames of the first ``n_episodes`` of ``split`` are cached."""
    return Path(cache_dir) / f"{split}_{image_size}px_{n_episodes}ep.npy"


def build_frame_cache(folder: Path, lengths, image_size: int, path: Path, workers: int = 1):
    """Decode the first ``len(lengths)`` videos of ``folder/obses`` into ``path``.

    Returns, and writes to a .json next to it, the source frame sizes seen and how
    many frames the videos have beyond their episode's length.
    """
    lengths = np.asarray(lengths, dtype=np.int64)
    videos = [Path(folder) / "obses" / VIDEO_NAME.format(i) for i in range(len(lengths))]
    missing = [v for v in videos if not v.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(videos)} videos are missing, e.g. {missing[0]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                    shape=(int(lengths.sum()), image_size, image_size, 3))
    jobs = [(str(v), image_size, int(n)) for v, n in zip(videos, lengths)]
    offsets = np.cumsum(lengths) - lengths
    source_hw, extra = set(), []
    logger.info("decoding %d videos of %s at %d px, %d workers, into %s", len(jobs), folder,
                image_size, workers, path)
    # Spawned decoding workers, kept off the GPU.
    pool = None
    if workers > 1:
        platforms = os.environ.get("JAX_PLATFORMS")
        os.environ["JAX_PLATFORMS"] = "cpu"
        try:
            pool = multiprocessing.get_context("spawn").Pool(workers)
        finally:
            if platforms is None:
                del os.environ["JAX_PLATFORMS"]
            else:
                os.environ["JAX_PLATFORMS"] = platforms
    try:
        results = (pool.imap(_read_video_job, jobs, chunksize=4) if pool
                   else map(_read_video_job, jobs))
        for i, (frames, info) in enumerate(results):
            out[offsets[i]:offsets[i] + lengths[i]] = frames
            source_hw.add(tuple(info["source_hw"]))
            extra.append(info["extra_frames"])
            if (i + 1) % 1000 == 0:
                logger.info("  %d / %d videos", i + 1, len(jobs))
        out.flush()
    except BaseException:
        del out
        tmp.unlink()
        raise
    finally:
        if pool:
            pool.close()
            pool.join()
    del out
    extra = np.asarray(extra)
    checks = {
        "source_hw": sorted(list(hw) for hw in source_hw),
        "extra_frames_min": int(extra.min()),
        "extra_frames_max": int(extra.max()),
    }
    with open(path.with_suffix(".json"), "w") as f:
        json.dump(checks, f)
    os.replace(tmp, path)
    return checks


def load_frames(folder: Path, lengths, image_size: int, cache_dir: Path, split: str,
                workers: int = 1, in_memory: bool = False):
    """``(frames, checks)``: the split's frames from the cache, built first if absent."""
    path = cache_path(cache_dir, split, image_size, len(lengths))
    if path.is_file():
        with open(path.with_suffix(".json")) as f:
            checks = json.load(f)
    else:
        checks = build_frame_cache(folder, lengths, image_size, path, workers)
    frames = np.load(path, mmap_mode=None if in_memory else "r")
    expected = (int(np.sum(lengths)), image_size, image_size, 3)
    if frames.shape != expected:
        raise ValueError(f"{path} holds frames of shape {frames.shape}, the episodes need "
                         f"{expected}; delete it to rebuild")
    return frames, checks


def load(dataset_cfg, seed=0):
    """``(train, val, checks)``, each split an ``(Episodes, frames)`` pair.

    The episodes are :func:`pusht_dataset.load`'s on the same settings, and
    ``frames`` is aligned with their rows; ``max_train_episodes`` caps the decoding.
    """
    root = Path(dataset_cfg.path).expanduser()
    image_size = int(dataset_cfg.image_size)
    cache_dir = (Path(dataset_cfg.cache_dir).expanduser() if dataset_cfg.get("cache_dir")
                 else root / "image_cache")
    workers = int(dataset_cfg.get("decode_workers") or 1)
    in_memory = bool(dataset_cfg.get("in_memory", False))
    train, val, checks = pusht_dataset.load(dataset_cfg, seed=seed)

    train_frames, frame_checks = load_frames(
        root / "train", train.lengths, image_size, cache_dir, "train", workers, in_memory)
    val_frames, _ = load_frames(
        root / "val", val.lengths, image_size, cache_dir, "val", workers, in_memory)
    checks = {**checks, **{f"video_{k}": v for k, v in frame_checks.items()}}
    return (train, train_frames), (val, val_frames), checks


def log_checks(checks: dict):
    """:func:`pusht_dataset.log_checks`, then the video checks."""
    pusht_dataset.log_checks(checks)
    if "video_source_hw" in checks:
        logger.info("videos: source frames %s; frames beyond the episode length %d-%d",
                    " ".join("x".join(map(str, hw)) for hw in checks["video_source_hw"]),
                    checks["video_extra_frames_min"], checks["video_extra_frames_max"])
        if checks["video_extra_frames_max"] > 0:
            logger.warning(
                "some videos are longer than their episode; frame t is read as states[t], "
                "which holds only if the extra frames are at the end")


def probe_metrics(pred, target) -> dict:
    """Errors of state features ``pred`` decoded from embeddings, against ``target``.

    Both ``[N, 8]`` (``FEATURE_NAMES``, arena units). Agent and block position
    error in px, block angle error in deg (the angle read off the decoded
    (sin, cos) pair), and agent velocity error in px/s; then each feature's R^2.
    """
    def dist_px(a, b):
        return pusht_dataset.ARENA_HALF * np.linalg.norm(a - b, axis=-1)

    angle = pusht_dataset._angle
    out = {
        "agent_pos_px": dist_px(pred[:, 0:2], target[:, 0:2]).mean(),
        "block_pos_px": dist_px(pred[:, 2:4], target[:, 2:4]).mean(),
        "block_angle_deg": pusht_dataset._angle_gap_deg(angle(pred), angle(target)).mean(),
        "agent_vel_px_s": dist_px(pred[:, 6:8], target[:, 6:8]).mean(),
    }
    y = np.asarray(target, dtype=np.float64)
    r2 = 1.0 - (np.sum(np.square(np.asarray(pred, dtype=np.float64) - y), axis=0)
                / np.maximum(np.sum(np.square(y - y.mean(0)), axis=0), 1e-12))
    out.update({f"r2_{name}": r2[i] for i, name in enumerate(FEATURE_NAMES)})
    return {name: float(value) for name, value in out.items()}


def probe_summary(errors: dict) -> str:
    """The probe part of the trainer's evaluation log line."""
    return (f"probe: agent {errors['agent_pos_px']:.2f} px, block {errors['block_pos_px']:.2f} "
            f"px {errors['block_angle_deg']:.2f} deg")


def stack_frames(span, horizon: int, frameskip: int, frame_stack: int):
    """``[B, L, S, S, 3]`` frame spans -> ``[B, horizon + 1, S, S, 3 * frame_stack]`` inputs.

    Span index ``s`` is frame ``t - frame_stack + 1 + s`` of a window starting at
    ``t`` (:meth:`ImageWindows.gather`), ``L = horizon * frameskip + frame_stack``.
    Model step ``j`` reads the ``frame_stack`` frames ending at ``t + j * frameskip``,
    oldest first along channels.
    """
    idx = frameskip * np.arange(horizon + 1)[:, None] + np.arange(frame_stack)[None, :]
    x = jnp.asarray(span)[:, idx]                      # [B, H+1, stack, S, S, 3]
    x = jnp.moveaxis(x, 2, -2)                         # [B, H+1, S, S, stack, 3]
    return x.reshape(x.shape[:-2] + (frame_stack * x.shape[-1],))


@dataclasses.dataclass(frozen=True)
class ImageWindows:
    """Windows over image :class:`Episodes`, assembled on the host: the one at flat
    index ``t`` is the steps ``t, t+k, ..., t+horizon*k`` (``k = frameskip``) and the
    ``horizon`` action chunks between them."""

    frames: np.ndarray         # [M, S, S, 3] uint8
    features: np.ndarray       # [M, D] float32: probe and state-loss targets
    actions: np.ndarray        # [M, A] float32
    episode_start: np.ndarray  # [M] int64
    starts: np.ndarray         # [W] int64
    horizon: int
    frameskip: int
    frame_stack: int

    @classmethod
    def create(cls, episodes: Episodes, frames, horizon: int, frameskip: int,
               frame_stack: int) -> "ImageWindows":
        if len(frames) != len(episodes.features):
            raise ValueError(f"{len(frames)} frames for {len(episodes.features)} steps")
        if int(frame_stack) < 1:
            raise ValueError("frame_stack must be >= 1")
        starts = episodes.window_starts(horizon, frameskip).astype(np.int64)
        if len(starts) == 0:
            raise ValueError(
                f"no episode is longer than horizon * frameskip = {horizon * frameskip} steps")
        return cls(frames, episodes.features, episodes.actions, episodes.episode_start(),
                   starts, int(horizon), int(frameskip), int(frame_stack))

    @property
    def span_length(self) -> int:
        return self.horizon * self.frameskip + self.frame_stack

    def gather(self, starts):
        """The windows at flat ``starts``: frame spans ``[B, L, S, S, 3]`` uint8 (see
        :func:`stack_frames`), action chunks ``[B, H, k*A]`` and features ``[B, H+1, D]``."""
        starts = np.asarray(starts, dtype=np.int64)
        offsets = np.arange(self.span_length) - (self.frame_stack - 1)
        rows = np.maximum(starts[:, None] + offsets, self.episode_start[starts][:, None])
        span = self.frames[rows.reshape(-1)].reshape(rows.shape + self.frames.shape[1:])
        features = self.features[starts[:, None] + self.frameskip * np.arange(self.horizon + 1)]
        actions = self.actions[starts[:, None] + np.arange(self.horizon * self.frameskip)]
        actions = actions.reshape(len(starts), self.horizon, self.frameskip * actions.shape[-1])
        return span, actions, features

    def sample(self, rng: np.random.Generator, batch_size: int):
        """``batch_size`` windows drawn uniformly, with replacement."""
        return self.gather(self.starts[rng.integers(0, len(self.starts), batch_size)])
