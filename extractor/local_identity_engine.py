"""Resident universal WavLM engine; reference-conditioned heads stay task-local."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from pathlib import Path
import torch


def _module_device(module) -> torch.device | None:
    for name in ('parameters', 'buffers'):
        tensors = getattr(module, name, None)
        if tensors is not None:
            tensor = next(iter(tensors()), None)
            if tensor is not None:
                return tensor.device
    return None


class LocalIdentityEngine:
    _local_identity_engine = True

    def __init__(self, device, directory):
        from .config import WAVLM_SV_MODEL
        from .model_pool import MODEL_POOL, pooled_encoder
        from .model_store import active_speaker_path
        target_device = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
        self.device = target_device
        self._force_cpu_fallback = False
        self._shared_verifier = None
        # Reuse the pooled WavLMSpeakerVerifier backbone when pointing at the
        # active global WavLM directory to avoid loading a duplicate 404 MB copy.
        if Path(directory).resolve() == Path(WAVLM_SV_MODEL).resolve():
            from .speaker import WavLMSpeakerVerifier
            verifier = pooled_encoder(WavLMSpeakerVerifier, str(target_device), WAVLM_SV_MODEL)
            self._shared_verifier = verifier
            # Keep self.device as 'cpu' for pool slot accounting; GPU residency
            # and eviction belong exclusively to the shared WavLMSpeakerVerifier.
            self.device = torch.device("cpu")
            with MODEL_POOL.lease(verifier._key, verifier._device) as raw:
                self.model = raw.model
                self.processor = raw.feature_extractor
            return
        from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
        self.model = WavLMForXVector.from_pretrained(str(directory), local_files_only=True,
            use_safetensors=active_speaker_path(directory).suffix == '.safetensors').to(self.device).eval()
        self.model.requires_grad_(False)
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(str(directory), local_files_only=True)

    @contextmanager
    def _backbone(self):
        from .model_pool import MODEL_POOL
        shared = self._shared_verifier
        lease = MODEL_POOL.lease(shared._key, shared._device) if shared is not None else nullcontext(self)
        with lease as owner:
            self.model = owner.model
            processor = owner.feature_extractor if shared is not None else self.processor
            try:
                yield owner, processor
            finally:
                if getattr(owner.model, '_local_force_cpu_fallback', False):
                    owner.device = torch.device('cpu')
                    owner._force_cpu_fallback = True
                else:
                    actual = _module_device(owner.model)
                    if actual is not None:
                        owner.device = actual

    def create_classifier(self, paths, **kwargs):
        from .local_identity_classifier import reference_conditioned_classifier
        with self._backbone() as (owner, processor):
            classifier = reference_conditioned_classifier(owner.model, processor, owner.device, paths, **kwargs)
            owner.device = classifier.references.device
            return classifier

    def score(self, classifier, wave):
        return self.score_batch(classifier, [wave], batch_size=1)[0]

    def score_batch(self, classifier, waves, batch_size=None):
        if not waves:
            return []
        from .local_identity_classifier import pooled_features_batch
        with self._backbone() as (owner, processor):
            pooled = pooled_features_batch(owner.model, processor, owner.device, waves, batch_size=batch_size)
            owner.device = pooled.device
            classifier.to(pooled.device)
            logits = classifier(pooled).detach().float().cpu().flatten()
            return [float(value) for value in logits]

    def to_device(self, device):
        if self._shared_verifier is not None:
            # Shared backbone lifetime/placement is owned by WavLMSpeakerVerifier.
            return False
        self.model.to(device=device, dtype=torch.float32)
        self.device = torch.device(device)
        return True

    def close(self):
        if self._shared_verifier is None:
            self.model.to('cpu')
