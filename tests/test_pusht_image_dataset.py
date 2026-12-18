"""The PushT image loader (hrl/utils/pusht_image_dataset.py) on tiny DINO-WM-format folders.

The folders are written here: states.pth etc. hold NumPy arrays (``_load_tensor`` is
patched to read them, so no PyTorch is needed), and the videos are mp4s whose frame
``t`` of episode ``i`` is a solid colour encoding ``(i, t)``, so a decoded row says
which step it shows.
"""

import os
import pickle

import numpy as np
import pytest
from omegaconf import OmegaConf

cv2 = pytest.importorskip("cv2")

from hrl.utils import pusht_dataset, pusht_image_dataset as pid  # noqa: E402
from hrl.utils.state_dataset import Episodes  # noqa: E402

SOURCE = 32  # px of the written videos
SIZE = 16    # px the loader resizes to


def colour(episode, t):
    # Steps wrap after 12, so only episodes of up to 12 steps decode uniquely.
    return np.array([10 + 20 * (t % 12), 30 + 25 * episode, 128], dtype=np.uint8)


def decode_colour(frame):
    """(episode, t) of a frame written with :func:`colour`."""
    r, g, _ = frame.reshape(-1, 3).mean(0)
    return int(round((g - 30) / 25)), int(round((r - 10) / 20))


def write_video(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10,
                             (SOURCE, SOURCE))
    assert writer.isOpened()
    for rgb in frames:
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    writer.release()


def write_split(folder, lengths, first_episode=0, extra_frames=None):
    """A DINO-WM split folder; episode ``i``'s agent_x is its global id (first_episode + i)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "obses").mkdir()
    n, t_max = len(lengths), max(lengths)
    states = np.zeros((n, t_max, 5), np.float32)
    velocities = np.zeros((n, t_max, 2), np.float32)
    rel = np.zeros((n, t_max, 2), np.float32)
    for i, length in enumerate(lengths):
        states[i, :, 0] = first_episode + i
        states[i, :, 1] = np.arange(t_max)
        states[i, :, 2:4] = 256.0
        rel[i, :, 0] = 1.0
        n_frames = length + (extra_frames or {}).get(i, 0)
        frames = [np.broadcast_to(colour(first_episode + i, t), (SOURCE, SOURCE, 3)).copy()
                  for t in range(n_frames)]
        write_video(folder / "obses" / pid.VIDEO_NAME.format(i), frames)
    abs_ = rel + states[..., :2]
    for name, arr in (("states", states), ("velocities", velocities),
                      ("rel_actions", rel), ("abs_actions", abs_)):
        with open(folder / f"{name}.pth", "wb") as f:
            np.save(f, arr)
    with open(folder / "seq_lengths.pkl", "wb") as f:
        pickle.dump(list(lengths), f)


@pytest.fixture(autouse=True)
def numpy_tensors(monkeypatch):
    monkeypatch.setattr(pusht_dataset, "_load_tensor", lambda path: np.load(path))


def config(path, **overrides):
    cfg = {
        "format": "dinowm_pusht_images", "name": "test", "path": str(path),
        "action_scale": 100.0, "frameskip": 1,
        "max_train_episodes": None, "image_size": SIZE,
        "frame_stack": 3, "cache_dir": None, "decode_workers": 1, "in_memory": False,
    }
    cfg.update(overrides)
    return OmegaConf.create(cfg)


def episode_and_step(episodes: Episodes):
    """Per row, the (global episode id, step) the features encode."""
    agent_x = episodes.features[:, 0] * pusht_dataset.ARENA_HALF + pusht_dataset.ARENA_CENTER
    agent_y = episodes.features[:, 1] * pusht_dataset.ARENA_HALF + pusht_dataset.ARENA_CENTER
    return np.round(agent_x).astype(int), np.round(agent_y).astype(int)


def assert_frames_match(episodes, frames):
    ids, steps = episode_and_step(episodes)
    decoded = np.array([decode_colour(f) for f in frames])
    np.testing.assert_array_equal(decoded[:, 0], ids)
    np.testing.assert_array_equal(decoded[:, 1], steps)


def test_cache_rows_line_up_with_episodes(tmp_path):
    write_split(tmp_path / "train", [7, 5, 9])
    write_split(tmp_path / "val", [6, 8], first_episode=3)
    (train, train_frames), (val, val_frames), checks = pid.load(config(tmp_path))
    assert train_frames.shape == (21, SIZE, SIZE, 3) and train_frames.dtype == np.uint8
    assert val_frames.shape == (14, SIZE, SIZE, 3)
    assert isinstance(train_frames, np.memmap)
    assert_frames_match(train, train_frames)
    assert_frames_match(val, val_frames)
    assert checks["video_source_hw"] == [[SOURCE, SOURCE]]
    assert checks["video_extra_frames_max"] == 0
    assert (tmp_path / "image_cache" / f"train_{SIZE}px_3ep.npy").is_file()
    assert (tmp_path / "image_cache" / f"val_{SIZE}px_2ep.npy").is_file()
    assert not list((tmp_path / "image_cache").glob("*.partial.npy"))


def test_second_load_reads_the_cache(tmp_path, monkeypatch):
    write_split(tmp_path / "train", [7, 5])
    write_split(tmp_path / "val", [6], first_episode=2)
    first = pid.load(config(tmp_path))

    def no_decoding(*args):
        raise AssertionError("decoded again")

    monkeypatch.setattr(pid, "read_video", no_decoding)
    second = pid.load(config(tmp_path, in_memory=True))
    np.testing.assert_array_equal(first[0][1], second[0][1])
    assert not isinstance(second[0][1], np.memmap)


def test_parallel_decoding_matches_serial(tmp_path, monkeypatch):
    write_split(tmp_path / "train", [7, 5, 9, 6])
    write_split(tmp_path / "val", [6], first_episode=4)
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    serial = pid.load(config(tmp_path, cache_dir=str(tmp_path / "serial")))
    parallel = pid.load(config(tmp_path, cache_dir=str(tmp_path / "parallel"),
                               decode_workers=2))
    np.testing.assert_array_equal(serial[0][1], parallel[0][1])
    np.testing.assert_array_equal(serial[1][1], parallel[1][1])
    # The workers' JAX_PLATFORMS=cpu does not leak into this process.
    assert "JAX_PLATFORMS" not in os.environ


def test_max_train_episodes_caps_decoding(tmp_path):
    write_split(tmp_path / "train", [7, 5, 9])
    write_split(tmp_path / "val", [6], first_episode=3)
    (train, frames), _, _ = pid.load(config(tmp_path, max_train_episodes=2))
    assert len(train.lengths) == 2 and len(frames) == 12
    assert (tmp_path / "image_cache" / f"train_{SIZE}px_2ep.npy").is_file()
    assert_frames_match(train, frames)


def test_short_video_raises(tmp_path):
    write_split(tmp_path / "train", [7, 5], extra_frames={1: -2})
    write_split(tmp_path / "val", [6], first_episode=2)
    with pytest.raises(ValueError, match="has 3 frames, its episode 5 steps"):
        pid.load(config(tmp_path))
    # Neither a cache nor the partial file it was being written into is left.
    assert not list((tmp_path / "image_cache").glob("train_*"))


def test_extra_frames_are_reported_and_trailing_ones_dropped(tmp_path):
    write_split(tmp_path / "train", [7, 5], extra_frames={0: 2})
    write_split(tmp_path / "val", [6], first_episode=2)
    (train, frames), _, checks = pid.load(config(tmp_path))
    assert checks["video_extra_frames_max"] == 2
    assert_frames_match(train, frames)


def make_windows(lengths, horizon, frameskip, frame_stack):
    lengths = np.asarray(lengths)
    m = int(lengths.sum())
    # frames[i] is filled with i % 256, features[:, 0] = row index.
    frames = np.broadcast_to((np.arange(m) % 256).astype(np.uint8)[:, None, None, None],
                             (m, 2, 2, 3)).copy()
    episodes = Episodes(np.arange(m, dtype=np.float32)[:, None].repeat(2, 1),
                        np.arange(m, dtype=np.float32)[:, None].repeat(2, 1), lengths)
    return episodes, pid.ImageWindows.create(episodes, frames, horizon, frameskip, frame_stack)


def test_windows_match_the_state_windows():
    episodes, windows = make_windows([6, 9, 4], horizon=2, frameskip=2, frame_stack=3)
    np.testing.assert_array_equal(windows.starts, episodes.window_starts(2, 2))
    span, actions, features = windows.gather(windows.starts)
    assert span.shape == (len(windows.starts), 2 * 2 + 3, 2, 2, 3)
    assert actions.shape == (len(windows.starts), 2, 4)
    np.testing.assert_array_equal(features[:, :, 0],
                                  windows.starts[:, None] + 2 * np.arange(3))
    # The chunk between steps j and j+1 holds the actions of rows t+2j, t+2j+1.
    np.testing.assert_array_equal(actions[:, :, ::2],
                                  windows.starts[:, None, None] + 2 * np.arange(2)[:, None]
                                  + np.arange(2)[None, :])


def test_frame_stacks_are_oldest_first_and_padded_at_episode_start():
    horizon, frameskip, stack = 2, 2, 3
    episodes, windows = make_windows([6, 9], horizon, frameskip, stack)
    starts = np.array([0, 1, 6, 8])   # two episode starts, and steps 1 and 2 in
    span, _, _ = windows.gather(starts)
    frames = np.asarray(pid.stack_frames(span, horizon, frameskip, stack))
    assert frames.shape == (4, horizon + 1, 2, 2, 3 * stack)
    episode_start = np.array([0, 0, 6, 6])
    for b, t in enumerate(starts):
        for j in range(horizon + 1):
            for s in range(stack):
                row = max(t + j * frameskip - (stack - 1) + s, episode_start[b])
                np.testing.assert_array_equal(frames[b, j, :, :, 3 * s:3 * s + 3], row % 256)


def test_horizon_zero_windows_are_one_stack_per_step():
    episodes, windows = make_windows([3, 4], horizon=0, frameskip=1, frame_stack=2)
    np.testing.assert_array_equal(windows.starts, np.arange(7))
    span, actions, features = windows.gather(windows.starts)
    assert span.shape == (7, 2, 2, 2, 3) and actions.shape == (7, 0, 2)
    frames = np.asarray(pid.stack_frames(span, 0, 1, 2))[:, 0]
    # Channels 0-2 the previous frame (the first one again at an episode's start),
    # channels 3-5 the step's own.
    np.testing.assert_array_equal(frames[:, 0, 0, 0], [0, 0, 1, 3, 3, 4, 5])
    np.testing.assert_array_equal(frames[:, 0, 0, 3], np.arange(7))


def test_probe_metrics_are_zero_on_the_truth():
    rng = np.random.default_rng(0)
    angle = rng.uniform(-np.pi, np.pi, 50)
    features = np.concatenate([rng.uniform(-1, 1, (50, 4)), np.sin(angle)[:, None],
                               np.cos(angle)[:, None], rng.normal(size=(50, 2))], axis=1)
    errors = pid.probe_metrics(features, features)
    for name in ("agent_pos_px", "block_pos_px", "block_angle_deg", "agent_vel_px_s"):
        assert errors[name] == pytest.approx(0.0, abs=1e-4)
    for name in pid.FEATURE_NAMES:
        assert errors[f"r2_{name}"] == pytest.approx(1.0)
    shifted = features.copy()
    shifted[:, 2] += 10 / pusht_dataset.ARENA_HALF
    assert pid.probe_metrics(shifted, features)["block_pos_px"] == pytest.approx(10.0, rel=1e-4)
