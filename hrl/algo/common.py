import inspect
import jax
import optax
from flax.struct import dataclass
from typing import Tuple
import jax.numpy as jnp
from hrl.utils import Experience


@dataclass
class TrainState:
    variables: jax.tree
    ema_variables: jax.tree
    opt_state: optax.OptState

class Algorithm:

    def init_train_state(self, cfg) -> TrainState:
        raise NotImplementedError('base class')

    def get_action(self, obs: jnp.ndarray, key: jax.random.PRNGKey, deterministic: bool = False) -> jax.Array:
        raise NotImplementedError('base class')

    def update(self, state: TrainState, experience: Experience, key: jax.random.PRNGKey, step: int) -> Tuple[TrainState, dict]:
        raise NotImplementedError('base class')


def resolve_dtype(dtype):
    """A dtype name (e.g. ``'bfloat16'``), jnp scalar type or dtype -> the dtype."""
    if isinstance(dtype, str):
        dtype = getattr(jnp, dtype)
    return jnp.dtype(dtype)


class DualDtypeWrapper:
    """Two clones of one flax module that share its parameters but compute at different
    dtypes. Calls use the inference clone unless given ``use_train=True``::

        dyn = DualDtypeWrapper(dynamics_model, infer_dtype='bfloat16')
        dyn.apply(params, z, u)                    # bfloat16
        dyn.apply(params, z, u, use_train=True)    # float32
    """

    def __init__(self, module, infer_dtype='bfloat16', train_dtype='float32'):
        self.module_class = type(module)
        self.infer_dtype = resolve_dtype(infer_dtype)
        self.train_dtype = resolve_dtype(train_dtype)
        self._infer = module.clone(dtype=self.infer_dtype)
        self._train = module.clone(dtype=self.train_dtype)

    def _route_call(self, method_name: str, use_train: bool, *args, **kwargs):
        instance = self._train if use_train else self._infer
        # Rebind ``apply(..., method=<bound method>)`` to the clone being called.
        method_arg = kwargs.get('method')
        if method_name == 'apply' and hasattr(method_arg, '__self__'):
            kwargs['method'] = getattr(instance, method_arg.__name__)
        return getattr(instance, method_name)(*args, **kwargs)

    def __getattr__(self, name: str):
        if name.startswith('_'):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )
        attr = getattr(self._infer, name)
        if not (inspect.ismethod(attr) and getattr(attr, '__self__', None) is self._infer):
            return attr

        def routed(*args, use_train: bool = False, **kwargs):
            return self._route_call(name, use_train, *args, **kwargs)

        routed.__name__ = name
        return routed

    def __repr__(self):
        return (f"DualDtypeWrapper({self.module_class.__name__}, "
                f"infer_dtype={self.infer_dtype.name}, "
                f"train_dtype={self.train_dtype.name})")
