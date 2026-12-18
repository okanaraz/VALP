import numpy as np


class EpisodeTracker:
    """Per-episode totals of per-step values for vectorized envs.

    Each key is reduced over an episode by its name prefix (after any ``debug/``
    namespace): ``min_`` takes the minimum, ``any_`` the maximum (did it ever happen),
    anything else the sum. :meth:`reset` returns the mean over the episodes completed
    since the last call.
    """

    _REDUCER_PREFIXES = (("min_", "min"), ("any_", "max"))

    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.episode_lens = np.zeros(num_envs)
        self.variables_to_track = {}
        self.reducers = {}
        self.completed_episodes = {'ep_lens': []}

    @classmethod
    def reducer_for(cls, key: str) -> str:
        name = key.rsplit('/', 1)[-1]
        for prefix, reducer in cls._REDUCER_PREFIXES:
            if name.startswith(prefix):
                return reducer
        return 'sum'

    @staticmethod
    def _empty(reducer: str, num_envs: int) -> np.ndarray:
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
        dones = np.asarray(tracker_dict["dones"], dtype=bool)
        for key in tracker_dict.keys():
            if key != "dones" and key not in self.reducers:
                self._register(key)

        for key, reducer in self.reducers.items():
            if key not in tracker_dict:
                continue
            current = np.asarray(self.variables_to_track[key], dtype=np.float64)
            value = np.asarray(tracker_dict[key], dtype=np.float64)
            if reducer == 'min':
                self.variables_to_track[key] = np.minimum(current, value)
            elif reducer == 'max':
                self.variables_to_track[key] = np.maximum(current, value)
            else:
                self.variables_to_track[key] = current + value
        self.episode_lens += 1
        if np.any(dones):
            for i in np.where(dones)[0]:
                for key, reducer in self.reducers.items():
                    value = self.variables_to_track[key][i]
                    if np.isfinite(value):
                        self.completed_episodes[key].append(value)
                    self.variables_to_track[key][i] = self._empty(reducer, 1)[0]

                self.completed_episodes['ep_lens'].append(self.episode_lens[i])
                self.episode_lens[i] = 0

    def reset(self):
        keys = list(self.completed_episodes.keys())
        dct = {k: np.mean(v) for k, v in self.completed_episodes.items() if len(v) > 0}
        for key in keys:
            self.completed_episodes[key] = []
        return dct
