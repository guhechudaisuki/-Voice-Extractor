"""Resident universal WavLM engine; reference-conditioned heads stay task-local."""
from pathlib import Path
import torch


class LocalIdentityEngine:
    _local_identity_engine = True

    def __init__(self, device, directory):
        from .config import WAVLM_SV_MODEL
        from .model_pool import MODEL_POOL, pooled_encoder
        from .model_store import active_speaker_path
        target_device = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
        self.device = target_device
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

    def create_classifier(self, paths, **kwargs):
        from .local_identity_classifier import reference_conditioned_classifier
        if self._shared_verifier is not None:
            from .model_pool import MODEL_POOL
            with MODEL_POOL.lease(self._shared_verifier._key, self._shared_verifier._device) as raw:
                self.model = raw.model
                return reference_conditioned_classifier(raw.model, raw.feature_extractor, raw.device, paths, **kwargs)
        return reference_conditioned_classifier(self.model, self.processor, self.device, paths, **kwargs)

    def score(self, classifier, wave):
        return self.score_batch(classifier, [wave], batch_size=1)[0]

    def score_batch(self, classifier, waves, batch_size=32):
        if not waves:
            return []
        from .local_identity_classifier import pooled_features_batch
        if self._shared_verifier is not None:
            from .model_pool import MODEL_POOL
            with MODEL_POOL.lease(self._shared_verifier._key, self._shared_verifier._device) as raw:
                self.model = raw.model
                pooled = pooled_features_batch(
                    raw.model, raw.feature_extractor, raw.device, waves, batch_size=batch_size
                )
                if pooled.device.type == "cpu" and str(raw.device).startswith("cuda"):
                    raw.device = torch.device("cpu")
                    MODEL_POOL._cpu_pinned.add(self._shared_verifier._key)
                classifier.to(pooled.device)
                logits = classifier(pooled).detach().float().cpu().flatten()
                return [float(v) for v in logits]
        pooled = pooled_features_batch(
            self.model, self.processor, self.device, waves, batch_size=batch_size
        )
        self.device = pooled.device
        classifier.to(pooled.device)
        logits = classifier(pooled).detach().float().cpu().flatten()
        return [float(v) for v in logits]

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
