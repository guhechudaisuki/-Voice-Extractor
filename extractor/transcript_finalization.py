"""Finalize genuine word timings before splitting, with acoustic fences intact."""
from .config import PARAFORMER_MODEL, PUNC_MODEL
from .word_boundaries import real_words, snap_boundaries
from .acoustic_qc import split_overlong_sentences


def finalize_transcripts(candidates, waveform, fragments, *, stem, clips_dir,
                         vad_tools, refine_crops, blocked=(), progress=None):
    by_candidate = {id(c): fragments.get((c.start, c.end), []) for c in candidates}
    chinese = {}
    for index, candidate in enumerate(candidates):
        if candidate.language == 'zh':
            candidate.text = candidate.whisper_text
            chinese[index] = candidate
    if chinese and (PARAFORMER_MODEL / 'model.pt').is_file() and (PUNC_MODEL / 'model.pt').is_file():
        refined = vad_tools.transcribe_waveforms({index:
            waveform[round(c.start * 16000):round(c.end * 16000)].detach().cpu().numpy()
            for index, c in chinese.items()}, progress=progress)
        for path, candidate in chinese.items():
            candidate.text = refined.get(path) or candidate.whisper_text
            words = real_words(getattr(vad_tools, 'word_timestamps', {}).get(path, []))
            if words:
                candidate.diagnostics['word_timestamps'] = [dict(word,
                    start=word['start'] + candidate.start, end=word['end'] + candidate.start)
                    for word in words if 0 <= word['start'] < word['end'] <= candidate.duration + .001]
    # Energy valleys propose cuts first; word protection is the final authority
    # within the independently certified identity interval, never outside it.
    refine_crops(candidates, waveform, blocked)
    barriers = [(span.start, span.end) for span in blocked]
    for candidate in candidates:
        protection = candidate.diagnostics.get('whole_sentence_protection') or {}
        if (protection.get('passed') is True
                and protection.get('span') == [candidate.start,candidate.end]):
            # Word timestamps may be incomplete at soft consonants. They cannot
            # shorten a homogeneous sentence already certified on its full audio.
            continue
        allowed = candidate.diagnostics.get('word_boundary_allowed_span', [candidate.start, candidate.end])
        lower, upper = allowed
        trimmed = candidate.diagnostics.get('stt_trimmed_span')
        if trimmed:
            lower, upper = max(lower, trimmed[0]), min(upper, trimmed[1])
        for name in ('local_identity_audit', 'acoustic_identity_audit'):
            certificate = candidate.diagnostics.get(name)
            if isinstance(certificate, dict) and certificate.get('passed'):
                span = certificate.get('source_span') or certificate.get('span')
                if span:
                    lower, upper = max(lower, span[0]), min(upper, span[1])
        for other in candidates:
            if other is candidate:
                continue
            if other.end <= candidate.start:
                lower = max(lower, other.end)
            elif other.start >= candidate.end:
                upper = min(upper, other.start)
        candidate.start, candidate.end, audit = snap_boundaries(
            candidate.start, candidate.end, candidate.diagnostics.get('word_timestamps', []),
            allowed=[(lower, upper)], blocked=barriers, waveform=waveform)
        candidate.diagnostics['word_boundary_refinement'] = audit
    rekeyed = {(c.start, c.end): by_candidate[id(c)] for c in candidates}
    return split_overlong_sentences(candidates, waveform.detach().float().cpu().numpy(), rekeyed)
