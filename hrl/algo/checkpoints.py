"""Reading the checkpoints of a pretrained world model."""

import os.path as op

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp

#: Checkpoint directory naming, as in ``OffPolicyTrainer.get_ckpt_manager``.
CKPT_STEP_PREFIX = "step"
CKPT_STEP_FORMAT_FIXED_LENGTH = 7


def assert_matching_shapes(template, loaded, source: str) -> None:
    """Raise unless every restored array has the shape of ``template``'s."""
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
            f"network shapes, so it cannot be loaded into this one:\n  "
            f"{listed}{more}"
        )


def open_source_checkpoints(run_dir: str) -> ocp.CheckpointManager:
    """A read-only manager over the ``checkpoints/`` of a finished run."""
    folder = op.abspath(op.join(run_dir, "checkpoints"))
    if not op.isdir(folder):
        raise FileNotFoundError(
            f"no checkpoints/ directory under {run_dir!r}. Pass the run directory, the "
            "one holding combined.yaml and checkpoints/."
        )
    return ocp.CheckpointManager(
        folder,
        ocp.Checkpointer(ocp.PyTreeCheckpointHandler()),
        options=ocp.CheckpointManagerOptions(
            step_prefix=CKPT_STEP_PREFIX,
            step_format_fixed_length=CKPT_STEP_FORMAT_FIXED_LENGTH,
        ),
    )
