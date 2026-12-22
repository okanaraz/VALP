import numpy as np


def _to_numpy(x):
    return np.asarray(x, dtype=np.float64)


class EpisodeTracker:
    """Per-episode returns, lengths and diagnostics of a vector env, averaged over the
    episodes completed since the last :meth:`reset`.

    A key is reduced over an episode according to its name (ignoring any ``debug/``
    style prefix): ``min_`` minimum, ``max_`` maximum, ``any_`` maximum of a 0/1
    indicator, ``frac_`` mean, anything else sum.
    """

    _REDUCER_PREFIXES = (
        ("min_", "min"),
        ("max_", "max"),
        ("any_", "max"),
        ("frac_", "mean"),
    )

    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.episode_lens = np.zeros(num_envs)
        self.variables_to_track = {}
        self.reducers = {}
        self.completed_episodes = {'ep_lens': []}

    @classmethod
    def reducer_for(cls, key: str) -> str:
        """The within-episode reduction of ``key``."""
        name = key.rsplit('/', 1)[-1]
        for prefix, reducer in cls._REDUCER_PREFIXES:
            if name.startswith(prefix):
                return reducer
        return 'sum'

    @staticmethod
    def _empty(reducer: str, num_envs: int) -> np.ndarray:
        """Neutral starting value of an episode for `reducer`."""
        if reducer == 'min':
            return np.full(num_envs, np.inf)
        if reducer == 'max':
            return np.full(num_envs, -np.inf)
        return np.zeros(num_envs)

    def _register(self, key: str):
        reducer = self.reducer_for(key)
        self.reducers[key] = reducer
        self.variables_to_track[key] = self._empty(reducer, self.num_envs)
        self.completed_episodes.setdefault(key, [])

    def initialize(self, tracker_dict: dict):
        for key in tracker_dict.keys():
            if key != "dones":
                self._register(key)

    def step(self, tracker_dict: dict):
        """Update tracker with step results."""
        dones = np.asarray(tracker_dict["dones"], dtype=bool)
        for key in tracker_dict.keys():
            if key != "dones" and key not in self.reducers:
                self._register(key)

        for key, reducer in self.reducers.items():
            if key not in tracker_dict:
                continue
            current = _to_numpy(self.variables_to_track[key])
            value = _to_numpy(tracker_dict[key])
            if reducer == 'min':
                self.variables_to_track[key] = np.minimum(current, value)
            elif reducer == 'max':
                self.variables_to_track[key] = np.maximum(current, value)
            else:  # 'sum' and 'mean' both accumulate; 'mean' divides on completion
                self.variables_to_track[key] = current + value
        self.episode_lens += 1
        # Record completed episodes
        if np.any(dones):
            for i in np.where(dones)[0]:
                for key, reducer in self.reducers.items():
                    value = self.variables_to_track[key][i]
                    if reducer == 'mean':
                        value = value / max(self.episode_lens[i], 1.0)
                    # A min/max key is still infinite if the episode never reported it.
                    if np.isfinite(value):
                        self.completed_episodes[key].append(value)
                    self.variables_to_track[key][i] = self._empty(reducer, 1)[0]

                self.completed_episodes['ep_lens'].append(self.episode_lens[i])
                self.episode_lens[i] = 0

    def reset(self):
        """Reset completed episodes."""
        keys = list(self.completed_episodes.keys())
        dct = {k: np.mean(v) for k, v in self.completed_episodes.items() if len(v) > 0}
        for key in keys:
            self.completed_episodes[key] = []
        return dct
