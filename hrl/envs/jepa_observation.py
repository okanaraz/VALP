"""PushT seen through a pretrained JEPA encoder: frames in, the frozen latent out.

``PushTGoalEnv(jepa_path=...)`` renders every step at 224 px, resizes it as
``hrl/utils/pusht_image_dataset.py`` resizes the dataset's frames, stacks the last
``frame_stack`` frames oldest first (the first frame repeated at a reset) and encodes
the stack with the run's target encoder. The ``observation`` is that
latent with the block's pose appended, which no network reads (``LatentSlice`` in
``hrl/algo/jepa_sac.py`` drops it); goals, reward and success stay the env's own, so
a VALP run planning with the JEPA predictor (``algo=valp_wm_pixels``) sees images
only through the latent.
"""

import functools
import os.path as op

import numpy as np
import yaml

#: The size the dataset's frames were rendered at.
SOURCE_SIZE = 224


@functools.lru_cache(maxsize=None)
def jepa_frame_encoder(run_dir: str, step=None):
    """``(encode, settings)`` for pretraining run ``run_dir``, built once per process.

    ``encode(stack)`` maps one uint8 ``[S, S, 3 * frame_stack]`` stack to its float32
    latent; ``settings`` holds the run's ``image_size``, ``frame_stack``, ``latent_dim``,
    ``frameskip`` and ``action_scale``.
    """
    import jax
    import jax.numpy as jnp
    from flax.serialization import from_state_dict

    from hrl.algo.jepa_dynamics import build_encoder
    from hrl.algo.checkpoints import open_source_checkpoints

    with open(op.join(run_dir, "combined.yaml")) as f:
        run_cfg = yaml.safe_load(f)
    dynamics, dataset = run_cfg["dynamics"], run_cfg["dataset"]
    settings = {
        "image_size": int(dataset["image_size"]),
        "frame_stack": int(dataset["frame_stack"]),
        "latent_dim": int(dynamics["latent_dim"]),
        "frameskip": int(dataset["frameskip"]),
        "action_scale": float(dataset["action_scale"]),
    }
    encoder = build_encoder(**dynamics)
    shape = (1, settings["image_size"], settings["image_size"], 3 * settings["frame_stack"])
    template = encoder.init(jax.random.PRNGKey(0), jnp.zeros(shape, jnp.uint8))
    manager = open_source_checkpoints(run_dir)
    step = manager.latest_step() if step is None else int(step)
    restored = manager.restore(step)
    params = jax.tree_util.tree_map(
        jnp.asarray, from_state_dict(template, restored["target_encoder"]))
    apply = jax.jit(encoder.apply)

    def encode(stack):
        return np.asarray(apply(params, stack[None]))[0].astype(np.float32)

    return encode, settings


class FrameStack:
    """The last ``frame_stack`` frames of one env, resized to ``image_size``; a reset
    fills the stack with its first frame. :meth:`stack` is the uint8
    ``[S, S, 3 * frame_stack]`` input of an image encoder, oldest frame first."""

    def __init__(self, image_size, frame_stack):
        self.image_size = int(image_size)
        self.frame_stack = int(frame_stack)
        if self.image_size <= 0 or self.frame_stack <= 0:
            raise ValueError("image_size and frame_stack must be positive")
        self.frames = []

    def push(self, rgb, reset=False):
        """Add the 224 px render ``rgb`` of one gym-pusht step."""
        import cv2

        if rgb.shape[:2] != (SOURCE_SIZE, SOURCE_SIZE):
            raise ValueError(f"expected a {SOURCE_SIZE}px render, got {rgb.shape}")
        size = self.image_size
        frame = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        if reset:
            self.frames = [frame] * self.frame_stack
        else:
            self.frames = self.frames[1:] + [frame]

    def stack(self):
        """The current stack, uint8 ``[S, S, 3 * frame_stack]``."""
        return np.concatenate(self.frames, axis=-1)


class JEPAFrames(FrameStack):
    """The frame stack of one env and its encoding by a JEPA run's frozen encoder."""

    def __init__(self, run_dir, step=None):
        self.encode, self.settings = jepa_frame_encoder(op.abspath(run_dir), step)
        super().__init__(self.settings["image_size"], self.settings["frame_stack"])

    def latent(self):
        """The encoding of the current stack."""
        return self.encode(self.stack())
