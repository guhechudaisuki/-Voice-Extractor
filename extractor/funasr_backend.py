"""Move all FunASR submodels and the runtime device arguments together."""
import torch


class FunASRBackend:
    def __init__(self, **kwargs):
        from funasr import AutoModel
        kwargs.pop('device', None)
        self.engine = AutoModel(device='cpu', **kwargs)
        self.device = 'cpu'

    def to_device(self, device):
        for name, config in (('model', 'kwargs'), ('punc_model', 'punc_kwargs'),
                             ('vad_model', 'vad_kwargs'), ('spk_model', 'spk_kwargs')):
            model = getattr(self.engine, name, None)
            if isinstance(model, torch.nn.Module):
                model.to(device)
            options = getattr(self.engine, config, None)
            if isinstance(options, dict):
                options['device'] = device
        self.device = device

    def _cif_timing(self, kwargs):
        predictor = getattr(self.engine.model, 'predictor', None)
        frontend = self.engine.kwargs.get('frontend')
        if (type(predictor).__name__ != 'CifPredictorV2' or not hasattr(frontend, 'frame_shift')
                or not hasattr(frontend, 'lfr_n')
                or self.engine.vad_model is not None):
            return self.engine.generate(**kwargs)
        activations = []

        def capture(_module, _inputs, output):
            if len(output) >= 3 and output[2].ndim == 2 and output[2].shape[0] == 1:
                activations.append(output[2][0].detach())

        handle = predictor.register_forward_hook(capture)
        try:
            results = self.engine.generate(**kwargs)
        finally:
            handle.remove()
        if (not results or len(results) != 1 or len(activations) != 1
                or results[0].get('timestamp') or not results[0].get('text')):
            return results
        frame_ms = float(frontend.frame_shift) * int(frontend.lfr_n)
        mass = activations[0].float().cpu().cumsum(0)
        if not mass.numel() or not torch.isfinite(mass[-1]):
            return results
        count = int(mass[-1].item())
        if count:
            boundaries = torch.arange(count, dtype=mass.dtype)
            starts = torch.searchsorted(mass, boundaries + 0.1)
            ends = torch.searchsorted(mass, boundaries + 0.9) + 1
            results[0]['cif_timestamp'] = list(zip((starts * frame_ms).tolist(), (ends * frame_ms).tolist()))
        return results

    def generate(self, **kwargs):
        if not hasattr(self.engine.model, 'predictor'):
            return self.engine.generate(**kwargs)
        results = self._cif_timing(kwargs)
        if self.engine.punc_model is not None and self.engine.vad_model is None:
            for result in results or ():
                text = result.get('text', '').strip()
                if text:
                    punctuated = self.engine.inference(text, model=self.engine.punc_model, kwargs=self.engine.punc_kwargs)
                    if punctuated and punctuated[0].get('text'):
                        result['text'] = punctuated[0]['text']
        return results
