"""The bundled HP2 separation algorithm with waveform input and stem output."""
import logging

import numpy as np
import torch

from .model_pool import ModelPool, cuda_with_fp32_retry, is_memory_error

LOGGER = logging.getLogger(__name__)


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

        def infer(fp32):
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
            # This is HP2's own separated high-band reconstruction, not post-export
            # mixing of raw audio (hf_restoration remains disabled).
            high_vocals = spec_utils.mirroring(self.data['high_end_process'], vocals, high, self.mp)
            try:
                waveform = spec_utils.cmb_spectrogram_to_wave(vocals, self.mp, high_size, high_vocals)
            except Exception as exc:
                message = str(exc).lower()
                if any(term in message for term in ('not finite', 'non-finite', 'nonfinite', 'must be finite',
                                                     'nan/inf', 'nan or inf', 'infs or nans')):
                    raise RuntimeError(f'UVR5 reconstruction non-finite: {exc}') from exc
                raise
            result = np.asarray(waveform)
            if not np.isfinite(result).all():
                raise RuntimeError('UVR5 output contains NaN/Inf')
            return result

        if self.device.type == 'cuda':
            try:
                result, self._disable_cudnn = cuda_with_fp32_retry(
                    infer, disable_cudnn=self._disable_cudnn, label='UVR5 HP2', logger=LOGGER)
            except RuntimeError as error:
                if is_memory_error(error):
                    raise
                LOGGER.warning('UVR5 HP2 禁用 cuDNN 后仍推理异常，永久切换至 FP32 CPU：%s', error)
                self.cpu_fallback()
                self._force_cpu_fallback = True
        if self.device.type == 'cpu':
            result = infer(True)
        # Preserve intermediate PCM16 quantization without wrap-around overflow.
        quantized = np.clip(np.rint(result * 32768.0), -32768.0, 32767.0).astype(np.int16)
        return quantized.astype(np.float32) / 32768.0, self.mp.param['sr']
