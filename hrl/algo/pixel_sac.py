"""VALP's high level from pixels: ``SAC_LATENT`` with a convolutional encoder, everything
trained online."""

from typing import Sequence

import flax.linen as nn
import jax.numpy as jnp

from .jepa_dynamics import ImageEncoder
from .latent_sac import SAC_LATENT, SimNorm


class PixelEncoder(nn.Module):
    """Flat uint8 stacks ``[..., S * S * 3 * frame_stack]`` -> SimNorm'd ``[..., latent_dim]``."""

    image_size: int
    frame_stack: int
    latent_dim: int
    channels: Sequence[int] = (32, 64, 128, 256)
    simnorm_dim: int = 8
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs, train: bool = False):
        shape = (self.image_size, self.image_size, 3 * self.frame_stack)
        x = obs.reshape(obs.shape[:-1] + shape)
        h = ImageEncoder(latent_dim=self.latent_dim, channels=tuple(self.channels),
                         dtype=self.dtype, name="image_encoder")(x, train=train)
        return SimNorm(self.simnorm_dim)(h)


class SAC_PIXEL(SAC_LATENT):
    """:class:`SAC_LATENT` on frame stacks, with :class:`PixelEncoder` as its encoder."""

    def __init__(
        self,
        *args,
        image_size=64,
        frame_stack=3,
        encoder_channels=(32, 64, 128, 256),
        **kwargs,
    ):
        from hrl.envs.pusht import image_obs_dim

        self.image_size = int(image_size)
        self.frame_stack = int(frame_stack)
        self.encoder_channels = tuple(int(c) for c in encoder_channels)
        expected = image_obs_dim(self.image_size, self.frame_stack)
        if int(kwargs["obs_dim"]) != expected:
            raise ValueError(
                f"a {self.image_size}px stack of {self.frame_stack} frames is {expected} "
                f"wide, the env observes {kwargs['obs_dim']} (is it built with image_obs, "
                "at the same pixel_image_size and pixel_frame_stack?)")
        super().__init__(*args, **kwargs)
        self.encoder = PixelEncoder(image_size=self.image_size, frame_stack=self.frame_stack,
                                    latent_dim=self.latent_dim,
                                    channels=self.encoder_channels)

    def split_high_level_obs(self, high_level_experience):
        # The pixel batch keeps the task goal in a field of its own.
        return (high_level_experience.start_obs, high_level_experience.final_obs,
                high_level_experience.desired_goal)
