import jax
import optax
from flax.struct import dataclass
from typing import Tuple
from hrl.utils import Experience, HighLevelExperience


@dataclass
class TrainState:
    variables: jax.tree
    ema_variables: jax.tree
    opt_state: optax.OptState

class Algorithm:
    """Base class of the algorithms ``OffPolicyTrainer`` drives."""

    def init_train_state(self, cfg) -> TrainState:
        raise NotImplementedError('base class')

    def get_action(self, state: TrainState, obs: dict, key: jax.Array,
                   deterministic: bool = False, **policy_aux):
        raise NotImplementedError('base class')

    def update(self, state: TrainState, low_level_experience: Experience,
               high_level_experience: HighLevelExperience, key: jax.Array,
               step: int) -> Tuple[TrainState, dict]:
        raise NotImplementedError('base class')


