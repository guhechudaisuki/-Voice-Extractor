"""Task-local frame reuse with sample-exact receptive-field ownership.

Kaldi fbank frames are local 25 ms observations. Reuse only frames whose entire
support is inside the queried waveform; no neural pooled identity is inherited.
Different sample phases have independent grids, so arbitrary trims stay exact.
"""
from collections import OrderedDict
from contextvars import ContextVar
from contextlib import contextmanager
import torch

_BUSES = ContextVar('episode_feature_buses', default=())


class _NonFiniteBlockError(Exception):
    """A shared block is unsafe; compute only the requested interval."""


class EpisodeFeatureBus:
    HOP = 160
    SUPPORT = 400
    BLOCK_FRAMES = 512
    MAX_PHASE_BLOCKS = 32

    def __init__(self, waveform):
        if waveform.ndim != 1 or waveform.dtype != torch.float32 or not waveform.is_contiguous():
            raise ValueError('Feature bus requires contiguous float32 mono PCM at 16 kHz')
        self.waveform = waveform
        self._blocks = {}
        self._phase_blocks = OrderedDict()
        self._prefix = {}
        self._phase_prefix = OrderedDict()
        self.computed_frames = 0
        self.reused_frames = 0

    def bounds(self, wave):
        if (wave.dtype != self.waveform.dtype or wave.device != self.waveform.device
                or not wave.is_contiguous() or wave.ndim != 1
                or wave.untyped_storage().data_ptr() != self.waveform.untyped_storage().data_ptr()):
            return None
        start = wave.storage_offset() - self.waveform.storage_offset()
        end = start + wave.numel()
        return (start, end) if 0 <= start < end <= len(self.waveform) else None

    def _get_block(self, key, block_start, compute):
        phase = key[1]
        store = self._blocks if phase == 0 else self._phase_blocks
        if key in store:
            if phase != 0:
                store.move_to_end(key)
            return store[key]
        available = min(self.BLOCK_FRAMES,
            1 + (len(self.waveform) - block_start - self.SUPPORT) // self.HOP)
        finish = block_start + (available - 1) * self.HOP + self.SUPPORT
        block_wave = self.waveform[block_start:finish]
        if not bool(torch.isfinite(block_wave).all()):
            raise _NonFiniteBlockError()
        values = compute(block_wave)
        if not bool(torch.isfinite(values).all()):
            raise _NonFiniteBlockError()
        if len(values) != available:
            raise ValueError('Feature backend does not satisfy the 25/10 ms frame contract')
        store[key] = values
        if phase != 0 and len(store) > self.MAX_PHASE_BLOCKS:
            evicted_key, _ = store.popitem(last=False)
            self._phase_prefix.pop(evicted_key, None)
        self.computed_frames += len(values)
        return values

    def _pieces(self, start, end, compute, version):
        if not 0 <= start < end <= len(self.waveform) or end - start < self.SUPPORT:
            raise ValueError('Frame query outside source or shorter than its support')
        count = 1 + (end - start - self.SUPPORT) // self.HOP
        phase = start % self.HOP
        first = start // self.HOP
        while count:
            block = first // self.BLOCK_FRAMES
            key = (version, phase, block)
            block_start = phase + block * self.BLOCK_FRAMES * self.HOP
            blk = self._get_block(key, block_start, compute)
            index = first - block * self.BLOCK_FRAMES
            take = min(count, len(blk) - index)
            yield key, blk, index, take
            first += take
            count -= take

    def _cached_frames(self, start, end, compute, version):
        pieces = [blk[index:index + take]
                  for _key, blk, index, take in self._pieces(start, end, compute, version)]
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces)

    def frames(self, start, end, compute, version):
        try:
            frames = self._cached_frames(start, end, compute, version)
        except _NonFiniteBlockError:
            return compute(self.waveform[start:end])
        self.reused_frames += len(frames)
        return frames

    def centered_frames(self, start, end, compute, version):
        try:
            frames = self._cached_frames(start, end, compute, version)
            moments, count = self._cached_pool(start, end, compute, version)
        except _NonFiniteBlockError:
            frames = compute(self.waveform[start:end])
            return frames - frames.mean(dim=0, keepdim=True)
        self.reused_frames += len(frames) + count
        return frames - moments[:frames.shape[-1]]

    def pool(self, start, end, compute, version):
        """Multiscale first/second moments from block prefix sums in O(blocks)."""
        try:
            moments, count = self._cached_pool(start, end, compute, version)
        except _NonFiniteBlockError:
            values = compute(self.waveform[start:end]).double()
            mean = values.mean(dim=0)
            return torch.cat((mean, (values.square().mean(dim=0) - mean.square()).clamp_min(0).sqrt())).float()
        self.reused_frames += count
        return moments

    def _cached_pool(self, start, end, compute, version):
        total, squared, count = None, None, 0
        for key, blk, index, take in self._pieces(start, end, compute, version):
            pstore = self._prefix if key[1] == 0 else self._phase_prefix
            if key not in pstore:
                values = blk.double()
                zero = values.new_zeros((1, values.shape[1]))
                sums = torch.cat((zero, values.cumsum(0)))
                squares = torch.cat((zero, values.square().cumsum(0)))
                if not bool(torch.isfinite(sums).all()) or not bool(torch.isfinite(squares).all()):
                    raise _NonFiniteBlockError()
                pstore[key] = (sums, squares)
                if key[1] != 0 and len(pstore) > self.MAX_PHASE_BLOCKS:
                    pstore.popitem(last=False)
            elif key[1] != 0:
                pstore.move_to_end(key)
            sums, squares = pstore[key]
            a, b = sums[index + take] - sums[index], squares[index + take] - squares[index]
            total = a if total is None else total + a
            squared = b if squared is None else squared + b
            count += take
        mean = total / count
        return torch.cat((mean, (squared / count - mean.square()).clamp_min(0).sqrt())).float(), count

    def clear(self):
        self._blocks.clear()
        self._phase_blocks.clear()
        self._prefix.clear()
        self._phase_prefix.clear()


@contextmanager
def feature_scope(*waveforms):
    buses = tuple(EpisodeFeatureBus(wave) for wave in waveforms)
    token = _BUSES.set(buses)
    try:
        yield buses
    finally:
        for bus in buses:
            bus.clear()
        _BUSES.reset(token)


def shared_fbank(wave, compute, version):
    for bus in _BUSES.get():
        bounds = bus.bounds(wave)
        if bounds is not None and len(wave) >= bus.SUPPORT:
            return bus.frames(*bounds, compute, version)
    return compute(wave)


def shared_fbank_centered(wave, compute, version):
    """Exact-interval CMN using prefix moments shared by all window scales."""
    for bus in _BUSES.get():
        bounds = bus.bounds(wave)
        if bounds is not None and len(wave) >= bus.SUPPORT:
            return bus.centered_frames(*bounds, compute, version)
    frames = compute(wave)
    return frames - frames.mean(dim=0, keepdim=True)
