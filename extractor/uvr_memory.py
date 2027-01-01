"""UVR5 4band_v2 separation with waveform input and stem output."""
import logging
from pathlib import Path

import numpy as np
import torch

from .model_pool import ModelPool, adaptive_batch_size, cuda_with_fp32_retry, is_memory_error
from .vocal_separator import load_separator_weights

LOGGER = logging.getLogger(__name__)
_HANN_WINDOWS = {}


def _uvr_inference(X_spec, device, model, aggressiveness, data, *, batch_size=1, on_oom_batch=None):
    """Run VR on independent, overlapping windows and join their cropped centers."""
    magnitude = np.abs(X_spec)
    phase = np.angle(X_spec)
    coef = magnitude.max() if magnitude.size else 0.0
    n_frame = magnitude.shape[2]
    window_size = data['window_size']
    # Match UVR5 make_padding, including the extra right ROI for exact multiples.
    pad_left = model.offset
    roi_size = window_size - 2 * pad_left or window_size
    pad_right = roi_size - n_frame % roi_size + pad_left
    n_window = int(np.ceil(n_frame / roi_size))
    if coef == 0.0 or n_window == 0:
        return np.zeros_like(magnitude), magnitude, np.exp(1.0j * phase)

    normalized = magnitude / coef
    model.eval()
    parameter = next(model.parameters(), None)
    is_half = parameter is not None and parameter.dtype == torch.float16
    step = max(1, int(batch_size)) if device.type == 'cuda' else 1

    def execute(left, right, count):
        nonlocal step
        padded = np.pad(normalized, ((0, 0), (0, 0), (left, right)), mode='constant')
        preds = []
        offset = 0
        while offset < count:
            windows = [padded[:, :, i * roi_size:i * roi_size + window_size]
                       for i in range(offset, min(offset + step, count))]
            X_mag_batch = torch.from_numpy(np.stack(windows, axis=0))
            if is_half:
                X_mag_batch = X_mag_batch.half()
            try:
                X_mag_batch = X_mag_batch.to(device)
                pred_np = model.predict(X_mag_batch, aggressiveness).detach().cpu().numpy()
            except Exception as err:
                if device.type != 'cuda' or len(windows) == 1 or not is_memory_error(err):
                    raise
            else:
                preds.extend(pred_np)
                offset += len(windows)
                continue
            finally:
                del X_mag_batch
            step = ModelPool._halve_cuda_batch(len(windows), 'UVR5 VR')
            if on_oom_batch is not None:
                on_oom_batch(step)
        return np.concatenate(preds, axis=2)

    with torch.no_grad():
        pred = execute(pad_left, pad_right, n_window)[:, :, :n_frame]
        if data['tta']:
            shift = roi_size // 2
            shifted = execute(pad_left + shift, pad_right + shift, n_window + 1)
            pred = (pred + shifted[:, :, shift:shift + n_frame]) * 0.5
    return pred * coef, magnitude, np.exp(1.0j * phase)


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


def _torch_spectrogram_to_wave(spec_s, hop_length, n_fft):
    """Reconstruct both channels together with librosa's centered, periodic Hann window."""
    window = _HANN_WINDOWS.get(n_fft)
    if window is None:
        window = torch.hann_window(n_fft, dtype=torch.float64, device='cpu')
        _HANN_WINDOWS[n_fft] = window
    spectrum = torch.from_numpy(np.ascontiguousarray(spec_s, dtype=np.complex128))
    return torch.istft(spectrum, n_fft=n_fft, hop_length=hop_length, window=window).numpy()


def _cmb_spectrogram_to_wave(spec_m, mp, extra_bins_h, extra_bins, spec_utils):
    bands = mp.param['band']
    bands_n = len(bands)
    modes = (mp.param['mid_side'], mp.param['mid_side_b2'], mp.param['reverse'])
    use_torch = not any(modes) and hasattr(torch, 'istft') and hasattr(torch, 'hann_window')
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

        band_wave = None
        if use_torch:
            try:
                band_wave = _torch_spectrogram_to_wave(spec_s, bp['hl'], bp['n_fft'])
            except Exception as exc:
                LOGGER.warning('UVR5 第 %d 频带 torch.istft 重建失败，改用 librosa：%s', band, exc)
        if not isinstance(band_wave, np.ndarray):
            band_wave = spec_utils.spectrogram_to_wave(spec_s, bp['hl'], *modes)
        wave = band_wave if band == 1 else np.add(wave, band_wave)
        if band < bands_n and bp['sr'] != bands[band + 1]['sr']:
            import librosa
            wave = librosa.resample(
                wave, orig_sr=bp['sr'], target_sr=bands[band + 1]['sr'],
                res_type='sinc_fastest' if band == 1 else 'scipy')
    return wave.T


class MemoryUVR:
    def __init__(self, model_path, device, *, is_hp3=False):
        from .config import UVR_ROOT

        state = load_separator_weights(Path(model_path))
        if any(key.startswith(("band_split.", "mask_estimators.")) for key in state):
            raise ValueError("检测到 Roformer 权重，请为该 .pth 模型选择配套的 .yaml 配置文件")
        from lib.lib_v5.model_param_init import ModelParameters
        from lib.lib_v5.nets_61968KB import CascadedASPPNet

        # Match the bundled AudioPre settings without reloading the checkpoint via pickle.
        self.mp = ModelParameters(str(UVR_ROOT / "lib/lib_v5/modelparams/4band_v2.json"))
        self.model = CascadedASPPNet(self.mp.param["bins"] * 2)
        try:
            self.model.load_state_dict(state, strict=True)
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ValueError("该权重与 UVR5 VR 的 4band_v2 CascadedASPPNet 架构不兼容，"
                             "请选择兼容的 .pth 模型") from exc
        self.model.eval()
        self.is_hp3 = is_hp3
        self.data = dict(postprocess=False, tta=False, window_size=512, agg=10, high_end_process="mirroring")
        self.device = torch.device('cpu')
        self._pool_gpu_dtype = torch.float16
        self._uvr_batch_size = None
        self._disable_cudnn = False
        self._force_cpu_fallback = False

    def cpu_fallback(self):
        self.model.cpu().float()
        self.device = torch.device('cpu')
        self._uvr_batch_size = None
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

        def remember_batch(step):
            self._uvr_batch_size = step

        def infer_gpu(fp32):
            if fp32 and self.device.type == 'cuda' and self._pool_gpu_dtype != torch.float32:
                self.model.float()
                self._pool_gpu_dtype = torch.float32
            batch_size = 1
            if self.device.type == 'cuda':
                batch_size = adaptive_batch_size(self.device, 1, tier_8gb=4, tier_16gb=8, tier_24gb=12)
                if self._uvr_batch_size is not None:
                    batch_size = min(batch_size, self._uvr_batch_size)
            with torch.inference_mode():
                prediction, magnitude, phase = _uvr_inference(
                    spectrum, self.device, self.model,
                    {'value': self.data['agg'] / 100., 'split_bin': bands[1]['crop_stop']}, self.data,
                    batch_size=batch_size, on_oom_batch=remember_batch)
            if not np.isfinite(prediction).all():
                raise RuntimeError('UVR5 prediction/spectrum contains NaN/Inf')
            if self.data['postprocess']:
                prediction = spec_utils.mask_silence(prediction, np.clip(magnitude - prediction, 0, np.inf))
            vocals = prediction * phase if self.is_hp3 else spectrum - prediction * phase
            if not np.isfinite(vocals).all():
                raise RuntimeError('UVR5 prediction/spectrum contains NaN/Inf')
            return vocals

        if self.device.type == 'cuda':
            try:
                vocals, self._disable_cudnn = cuda_with_fp32_retry(
                    infer_gpu, disable_cudnn=self._disable_cudnn, label='UVR5 VR', logger=LOGGER)
            except RuntimeError as error:
                if is_memory_error(error):
                    raise
                LOGGER.warning('UVR5 VR 禁用 cuDNN 后仍推理异常，永久切换至 FP32 CPU：%s', error)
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
