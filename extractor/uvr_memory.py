"""The bundled HP2 separation algorithm with waveform input and stem output."""
import logging

import numpy as np
import torch

from .model_pool import ModelPool, cuda_with_fp32_retry, is_memory_error

LOGGER = logging.getLogger(__name__)


def _fft_lp_filter(spec, bin_start, bin_stop):
    gain = 1.0
    for index in range(bin_start, bin_stop):
        gain -= 1 / (bin_stop - bin_start)
        spec[:, index, :] = gain * spec[:, index, :]
    spec[:, bin_stop:, :] = 0
    return spec


def _fft_hp_filter(spec, bin_start, bin_stop):
    gain = 1.0
    for index in range(bin_start, bin_stop, -1):
        gain -= 1 / (bin_start - bin_stop)
        spec[:, index, :] = gain * spec[:, index, :]
    spec[:, 0 : bin_stop + 1, :] = 0
    return spec


def _cmb_spectrogram_to_wave(spec_m, mp, extra_bins_h, extra_bins, spec_utils):
    import librosa

    bands = mp.param['band']
    bands_n = len(bands)
    offset = 0
    for band in range(1, bands_n + 1):
        bp = bands[band]
        spec_s = np.zeros(shape=(2, bp['n_fft'] // 2 + 1, spec_m.shape[2]), dtype=complex)
        width = bp['crop_stop'] - bp['crop_start']
        spec_s[:, bp['crop_start']:bp['crop_stop'], :] = spec_m[:, offset:offset + width, :]
        offset += width

        if band == bands_n:
            if extra_bins_h:
                max_bin = bp['n_fft'] // 2
                spec_s[:, max_bin - extra_bins_h:max_bin, :] = extra_bins[:, :extra_bins_h, :]
            if bp['hpf_start'] > 0:
                _fft_hp_filter(spec_s, bp['hpf_start'], bp['hpf_stop'] - 1)
        else:
            if band > 1:
                _fft_hp_filter(spec_s, bp['hpf_start'], bp['hpf_stop'] - 1)
            _fft_lp_filter(spec_s, bp['lpf_start'], bp['lpf_stop'])

        band_wave = spec_utils.spectrogram_to_wave(
            spec_s, bp['hl'], mp.param['mid_side'], mp.param['mid_side_b2'], mp.param['reverse'])
        wave = band_wave if band == 1 else np.add(wave, band_wave)
        if band < bands_n:
            wave = librosa.resample(
                wave, orig_sr=bp['sr'], target_sr=bands[band + 1]['sr'],
                res_type='sinc_fastest' if band == 1 else 'scipy')
    return wave.T


class MemoryUVR:
    def __init__(self, model_path, device):
        from vr import AudioPre
        pre = AudioPre(agg=10, model_path=str(model_path), device=torch.device('cpu'),
                       is_half=False, tta=False)
        self.model, self.mp, self.data = pre.model, pre.mp, pre.data
        self.device = torch.device('cpu')
        self._pool_gpu_dtype = torch.float16
        self._disable_cudnn = False
        self._force_cpu_fallback = False

    def cpu_fallback(self):
        self.model.cpu().float()
        self.device = torch.device('cpu')
        ModelPool._release_cuda_cache()

    def separate(self, samples, sample_rate):
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim == 1:
            samples = samples[:, None]
        if not np.isfinite(samples).all():
            samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
        target_sr = int(self.mp.param['sr'])
        expected_frames = max(0, int(round(samples.shape[0] * target_sr / float(sample_rate))))
        if samples.size == 0 or float(np.max(np.abs(samples))) == 0.0:
            return np.zeros((expected_frames, 2), dtype=np.float32), target_sr

        import torchaudio
        from lib.lib_v5 import spec_utils
        from lib.utils import inference

        waves, spectra = {}, {}
        bands = self.mp.param['band']
        for band in range(len(bands), 0, -1):
            parameters = bands[band]
            source = samples.T if band == len(bands) else waves[band + 1]
            rate = sample_rate if band == len(bands) else bands[band + 1]['sr']
            if rate == parameters['sr']:
                waves[band] = source
            else:
                try:
                    t_src = torch.from_numpy(np.ascontiguousarray(source, dtype=np.float32))
                    waves[band] = torchaudio.functional.resample(
                        t_src, orig_freq=int(rate), new_freq=int(parameters['sr'])
                    ).numpy()
                except Exception:
                    import librosa
                    waves[band] = librosa.resample(
                        source, orig_sr=rate, target_sr=parameters['sr'], res_type=parameters['res_type'])
            if waves[band].shape[0] == 1:
                waves[band] = np.repeat(waves[band], 2, axis=0)
            spectra[band] = spec_utils.wave_to_spectrogram_mt(
                waves[band], parameters['hl'], parameters['n_fft'], self.mp.param['mid_side'],
                self.mp.param['mid_side_b2'], self.mp.param['reverse'])
            if band == len(bands):
                high_size = ((parameters['n_fft'] // 2 - parameters['crop_stop'])
                             + self.mp.param['pre_filter_stop'] - self.mp.param['pre_filter_start'])
                high = spectra[band][:, parameters['n_fft'] // 2 - high_size:parameters['n_fft'] // 2, :]
        spectrum = spec_utils.combine_spectrograms(spectra, self.mp)
        high = high[:, :, :spectrum.shape[2]]
        if not np.isfinite(high).all():
            high = np.nan_to_num(high, nan=0.0, posinf=0.0, neginf=0.0)
        if not np.isfinite(spectrum).all():
            spectrum = np.nan_to_num(spectrum, nan=0.0, posinf=0.0, neginf=0.0)
        if spectrum.size == 0 or float(np.max(np.abs(spectrum))) == 0.0:
            return np.zeros((expected_frames, 2), dtype=np.float32), target_sr

        def infer_gpu(fp32):
            if fp32 and self.device.type == 'cuda' and self._pool_gpu_dtype != torch.float32:
                self.model.float()
                self._pool_gpu_dtype = torch.float32
            with torch.inference_mode():
                prediction, magnitude, phase = inference(spectrum, self.device, self.model,
                    {'value': self.data['agg'] / 100., 'split_bin': bands[1]['crop_stop']}, self.data)
            if not np.isfinite(prediction).all():
                raise RuntimeError('UVR5 prediction/spectrum contains NaN/Inf')
            if self.data['postprocess']:
                prediction = spec_utils.mask_silence(prediction, np.clip(magnitude - prediction, 0, np.inf))
            vocals = spectrum - prediction * phase
            if not np.isfinite(vocals).all():
                raise RuntimeError('UVR5 prediction/spectrum contains NaN/Inf')
            return vocals

        if self.device.type == 'cuda':
            try:
                vocals, self._disable_cudnn = cuda_with_fp32_retry(
                    infer_gpu, disable_cudnn=self._disable_cudnn, label='UVR5 HP2', logger=LOGGER)
            except RuntimeError as error:
                if is_memory_error(error):
                    raise
                LOGGER.warning('UVR5 HP2 禁用 cuDNN 后仍推理异常，永久切换至 FP32 CPU：%s', error)
                self.cpu_fallback()
                self._force_cpu_fallback = True
        if self.device.type == 'cpu':
            vocals = infer_gpu(True)

        # This is HP2's own separated high-band reconstruction, not post-export
        # mixing of raw audio (hf_restoration remains disabled).
        try:
            high_vocals = spec_utils.mirroring(self.data['high_end_process'], vocals, high, self.mp)
            waveform = _cmb_spectrogram_to_wave(vocals, self.mp, high_size, high_vocals, spec_utils)
        except Exception as exc:
            message = str(exc).lower()
            if any(term in message for term in ('not finite', 'non-finite', 'nonfinite', 'must be finite',
                                                 'nan/inf', 'nan or inf', 'infs or nans')):
                raise RuntimeError(f'UVR5 reconstruction non-finite: {exc}') from exc
            raise
        result = np.asarray(waveform)
        if not np.isfinite(result).all():
            raise RuntimeError('UVR5 output contains NaN/Inf')
        # Preserve intermediate PCM16 quantization without wrap-around overflow.
        quantized = np.clip(np.rint(result * 32768.0), -32768.0, 32767.0).astype(np.int16)
        return quantized.astype(np.float32) / 32768.0, self.mp.param['sr']
