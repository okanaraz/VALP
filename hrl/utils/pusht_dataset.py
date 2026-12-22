"""DINO-WM's PushT release (https://osf.io/bmw48, folder ``pusht_noise``), read as a
state-space dynamics dataset.

Each of ``train/`` and ``val/`` holds padded ``[N, T_max, .]`` tensors whose first
``seq_lengths[i]`` steps are real:

    states.pth         agent_x, agent_y, block_x, block_y, block_angle   (px, rad)
    velocities.pth     agent_vx, agent_vy                                (px/s)
    rel_actions.pth    PD target minus the agent's position              (px)
    seq_lengths.pkl    the N lengths

``actions[i, t]`` is the target applied at ``states[i, t]``. Actions are divided by
``action_scale``, the units ``PushTGoalEnv`` takes them in. Each state becomes the 8
``FEATURE_NAMES``: positions as ``(p - 256) / 256``, velocities divided by 256, and the
block angle as (sin, cos).
"""

import logging
import pickle
from pathlib import Path

import numpy as np

from .state_dataset import Episodes

logger = logging.getLogger(__name__)

FEATURE_NAMES = (
    "agent_x", "agent_y", "block_x", "block_y",
    "block_sin", "block_cos", "agent_vx", "agent_vy",
)
#: Recorded by scripts/pretrain_dynamics.py and checked when VALP-WM loads a model.
FEATURE_VERSION = "arena-units"
#: Positions map to (p - ARENA_CENTER) / ARENA_HALF; velocities to v / ARENA_HALF.
ARENA_CENTER = 256.0
ARENA_HALF = 256.0
#: Width of one env action, the PD target. A model input is ``frameskip`` of them.
ACTION_DIM = 2
#: (sin, cos) feature pairs a dynamics model should keep on the unit circle.
ANGLE_PAIRS = ((4, 5),)

_AGENT_POS = slice(0, 2)
_BLOCK_POS = slice(2, 4)
_BLOCK_SIN, _BLOCK_COS = 4, 5

#: Past either threshold the block counts as having moved (see :func:`rollout_metrics`).
MOVING_PX = 1.0
MOVING_DEG = 1.0


def state_features(states, velocities):
    """``[..., 5]`` states (px, rad) and ``[..., 2]`` agent velocities (px/s) -> ``[..., 8]``."""
    angle = states[..., 4:5]
    return np.concatenate(
        [(states[..., :4] - ARENA_CENTER) / ARENA_HALF, np.sin(angle), np.cos(angle),
         velocities / ARENA_HALF], axis=-1
    ).astype(np.float32)


def _load_tensor(path: Path) -> np.ndarray:
    try:
        import torch
    except ImportError as e:
        raise ImportError(f"reading {path.name} needs PyTorch (the CPU build is enough)") from e
    return torch.load(path, map_location="cpu", weights_only=True).numpy()


def _cosine(u, v):
    return float(np.sum(u * v) / np.sqrt(np.sum(u * u) * np.sum(v * v) + 1e-12))


def _read_split(folder: Path, action_scale: float):
    """One split folder as :class:`Episodes`, plus a check of the action alignment."""
    states = _load_tensor(folder / "states.pth")
    velocities = _load_tensor(folder / "velocities.pth")
    actions = _load_tensor(folder / "rel_actions.pth")
    with open(folder / "seq_lengths.pkl", "rb") as f:
        lengths = np.array([int(n) for n in pickle.load(f)], dtype=np.int64)
    n, t_max = states.shape[:2]
    if (velocities.shape[:2] != (n, t_max) or actions.shape[:2] != (n, t_max)
            or len(lengths) != n or lengths.max() > t_max):
        raise ValueError(
            f"{folder}: inconsistent files -- states {states.shape}, velocities "
            f"{velocities.shape}, actions {actions.shape}, {len(lengths)} lengths up to "
            f"{lengths.max()}"
        )
    valid = np.arange(t_max) < lengths[:, None]
    flat_states = states[valid]
    actions_px = actions[valid].astype(np.float32)

    episodes = Episodes(state_features(flat_states, velocities[valid]),
                        actions_px / np.float32(action_scale), lengths)
    # The action at t should explain the agent's move from t to t+1 better than the
    # action at t+1 does.
    pos = flat_states[:, :2]
    t = episodes.window_starts(1, 1)
    move = pos[t + 1] - pos[t]
    checks = {
        "cos_same_step": _cosine(move, actions_px[t]),
        "cos_next_step": _cosine(move, actions_px[t + 1]),
    }
    return episodes, checks


def load_dinowm_pusht(path, action_scale=1.0, max_train_episodes=None):
    """``(train, val, checks)`` from the unzipped ``pusht_noise`` folder.

    ``max_train_episodes`` keeps the first that many training episodes; ``checks``
    are computed on the training files.
    """
    if not float(action_scale) > 0.0:
        raise ValueError(f"action_scale must be positive, got {action_scale!r}")
    root = Path(path).expanduser()
    if not ((root / "train").is_dir() and (root / "val").is_dir()):
        raise FileNotFoundError(
            f"{root} has no train/ and val/. Point dataset.path at the unzipped "
            "pusht_noise folder of DINO-WM's release (https://osf.io/bmw48)."
        )
    train, checks = _read_split(root / "train", action_scale)
    val, _ = _read_split(root / "val", action_scale)
    if max_train_episodes is not None:
        train = train.select(np.arange(min(int(max_train_episodes), len(train.lengths))))
    return train, val, checks


# The dataset interface OfflineDynamicsTrainer reads (see DATASET_FORMATS in
# hrl/trainer/offline_dynamics.py).

def load(dataset_cfg, seed=0):
    """:func:`load_dinowm_pusht` on the ``dataset`` section of the pretraining config."""
    return load_dinowm_pusht(
        dataset_cfg.path,
        action_scale=dataset_cfg.action_scale,
        max_train_episodes=dataset_cfg.max_train_episodes,
    )


def describe(episodes: Episodes) -> str:
    """One clause on what a split holds, for the trainer's data summary."""
    return f"the block moves on {100 * block_moving_fraction(episodes):.1f}% of steps"


def log_checks(checks: dict):
    """Log the checks :func:`load_dinowm_pusht` returned."""
    logger.info(
        "action alignment: cos(agent move t -> t+1, action) = %.3f for the action "
        "stored at t, %.3f for the one at t+1", checks["cos_same_step"],
        checks["cos_next_step"])
    if checks["cos_next_step"] > checks["cos_same_step"]:
        logger.warning(
            "the action stored at t+1 explains the move from t to t+1 better than the "
            "one at t: the actions may be shifted one step against the states")


def _angle(features):
    return np.arctan2(features[..., _BLOCK_SIN], features[..., _BLOCK_COS])


def _angle_gap_deg(a, b):
    """``|a - b|`` in degrees, wrapped to [0, 180]."""
    return np.degrees(np.abs((a - b + np.pi) % (2 * np.pi) - np.pi))


def block_moving_fraction(episodes: Episodes) -> float:
    """Share of steps on which the block moved at all (> 0.1 px or 0.1 deg)."""
    t = episodes.window_starts(1, 1)
    before, after = episodes.features[t], episodes.features[t + 1]
    shift = ARENA_HALF * np.linalg.norm(after[:, _BLOCK_POS] - before[:, _BLOCK_POS], axis=-1)
    turn = _angle_gap_deg(_angle(after), _angle(before))
    return float(np.mean((shift > 0.1) | (turn > 0.1)))


def rollout_metrics(x0, target, pred, horizons) -> dict:
    """Open-loop prediction errors in PushT's own units.

    ``x0`` ``[N, D]`` are the start states and ``target``/``pred`` ``[N, H, D]`` the
    true and predicted states after 1..H model steps. Per horizon ``h``: agent and
    block position error (px) and block angle error (deg) over all windows, then the
    block errors over the windows where the block moved, each beside the error of
    predicting that it stayed put (``_still``).
    """
    out = {}
    x0_angle = _angle(x0)

    def dist_px(a, b):
        return ARENA_HALF * np.linalg.norm(a - b, axis=-1)

    for h in horizons:
        p, y = pred[:, h - 1], target[:, h - 1]
        block_err = dist_px(p[:, _BLOCK_POS], y[:, _BLOCK_POS])
        angle_err = _angle_gap_deg(_angle(p), _angle(y))
        still_err = dist_px(x0[:, _BLOCK_POS], y[:, _BLOCK_POS])
        still_angle_err = _angle_gap_deg(x0_angle, _angle(y))
        moving = (still_err > MOVING_PX) | (still_angle_err > MOVING_DEG)
        out[f"agent_pos_px_h{h}"] = dist_px(p[:, _AGENT_POS], y[:, _AGENT_POS]).mean()
        out[f"block_pos_px_h{h}"] = block_err.mean()
        out[f"block_angle_deg_h{h}"] = angle_err.mean()
        out[f"moving_frac_h{h}"] = moving.mean()
        if moving.any():
            out[f"moving_block_pos_px_h{h}"] = block_err[moving].mean()
            out[f"moving_block_pos_px_still_h{h}"] = still_err[moving].mean()
            out[f"moving_block_angle_deg_h{h}"] = angle_err[moving].mean()
            out[f"moving_block_angle_deg_still_h{h}"] = still_angle_err[moving].mean()
    return {name: float(value) for name, value in out.items()}


def eval_summary(errors: dict, h: int) -> str:
    """The horizon-``h`` part of the trainer's evaluation log line."""
    def err(name):
        return errors.get(f"{name}_h{h}", float("nan"))

    return (f"h{h}: agent {err('agent_pos_px'):.2f} px, block {err('block_pos_px'):.2f} px "
            f"{err('block_angle_deg'):.2f} deg, moving block {err('moving_block_pos_px'):.2f} "
            f"px (still {err('moving_block_pos_px_still'):.2f})")
