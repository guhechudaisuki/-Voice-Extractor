"""Bounded, per-job reuse of exact local identity inputs; never persisted."""
from collections import OrderedDict
import hashlib
import math


class LocalScoreCache:
    def __init__(self, models, maximum_entries=8192):
        if type(maximum_entries) is not int or maximum_entries < 1:
            raise ValueError('Local score cache must have a positive entry limit')
        self.models = models
        self.maximum_entries = maximum_entries
        self.values = OrderedDict()
        self.hits = self.misses = 0

    @staticmethod
    def _sample_key(wave):
        samples = wave.detach().cpu().contiguous().numpy()
        return (samples.dtype.str, samples.shape,
                hashlib.sha256(memoryview(samples).cast('B')).digest())

    def __call__(self, wave):
        from .local_identity_classifier import score_window

        key = self._sample_key(wave)
        if key in self.values:
            self.hits += 1
            self.values.move_to_end(key)
            return self.values[key]
        self.misses += 1
        value = score_window(self.models, wave)
        if math.isfinite(value):
            self.values[key] = value
            if len(self.values) > self.maximum_entries:
                self.values.popitem(last=False)
        return value

    def score_many(self, waves, batch_size=None):
        if not waves:
            return []
        from .local_identity_classifier import score_windows

        keys = [self._sample_key(wave) for wave in waves]
        results = [None] * len(waves)
        missing_keys = []
        missing_waves = []
        missing_map = {}
        for idx, (key, wave) in enumerate(zip(keys, waves)):
            if key in self.values:
                self.hits += 1
                self.values.move_to_end(key)
                results[idx] = self.values[key]
            else:
                self.misses += 1
                if key not in missing_map:
                    missing_map[key] = len(missing_keys)
                    missing_keys.append(key)
                    missing_waves.append(wave)
        if missing_waves:
            computed = score_windows(self.models, missing_waves, batch_size=batch_size)
            key_to_val = dict(zip(missing_keys, computed))
            for key, value in key_to_val.items():
                if math.isfinite(value):
                    self.values[key] = value
                    if len(self.values) > self.maximum_entries:
                        self.values.popitem(last=False)
            for idx, key in enumerate(keys):
                if results[idx] is None:
                    results[idx] = key_to_val[key]
        return results
