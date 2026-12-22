import jax
import optax
from flax.struct import dataclass


@dataclass
class TrainState:
    variables: jax.tree
    ema_variables: jax.tree
    opt_state: optax.OptState
