import jax.numpy as jnp
import flax.linen as nn


def mish(x):
    return x * jnp.tanh(nn.softplus(x))
