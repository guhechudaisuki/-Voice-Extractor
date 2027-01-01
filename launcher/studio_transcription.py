"""Transcription queues, cross-process leases, worker engines and LLM correction."""
from __future__ import annotations

import copy
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
import json
import logging
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
from types import MappingProxyType
import uuid
from typing import Mapping
import weakref

from extractor.asr_backend import normalize_audio_transcriptions_url
from extractor.languages import (
    normalize_stt_language, normalize_transcript_punctuation, resolve_detected_language,
)
from extractor.llm_correction import SubtitleContextIndex, normalize_chat_completions_url
from extractor.subtitles import SUBTITLE_SUFFIXES, SubtitleGuide, discover_subtitle_for_target
from extractor.types import TimeSpan
from extractor.whisper_vulkan import parse_verbose_json
from launcher import review_store
from launcher.audio_export import (
    _effective_audio_source, _partial_keeps_orig, stt_edit_signature as _stt_edit_signature,
)
from launcher.corpus_worker import _row_speaker as _speaker
from launcher.desktop_bootstrap import ASR_BY_ID, ASR_MODELS, InstallLayout
from launcher.desktop_settings import DEFAULT_SETTINGS
from launcher.media_probe import win_cli_path
from launcher.training_material import edited_language, partial_intervals
from launcher.studio_batches import (
    _batch_access, _finite_number, _is_remaining_sentence, _manifest_output_path, _reviewable_segments, _row_audio, _sb,
)
from launcher.studio_preferences import _contains_api_key, _same_api_url


_STT_LOG_MAX_BYTES = 8 * 1024 * 1024
_STT_FLUSH_COUNT = 10
_STT_FLUSH_INTERVAL = 2.0
_DIRECT_STT_ENGINES = ("whisper_vulkan", "openai_api")
_STT_SETTING_NAMES = ("asr_engine", "asr_model", "asr_model_path", "asr_api_base_url", "asr_api_model", "stt_language")
_REMOTE_STT_CHANGED = "ASR 接口地址或凭据已变更，已取消旧任务，请重新转写"


def _manual_stt_text(review):
    if review.get("label") != "partial":
        return not review.get("boundary_stt_auto") and bool(str(review.get("revised_text") or "").strip())
    if review.get("partial_stt_auto"):
        return False
    return bool(str(review.get("partial_text") or "").strip() or any(
        str(piece.get("text") or "").strip() for piece in review.get("partial_texts") or ()
        if isinstance(piece, dict)
    ))


class _STTCancelled(RuntimeError):
    pass


@dataclass(frozen=True, eq=False)
class _RawSTT:
    settings: Mapping[str, object]
    force: bool = False
    task_id: str | None = None


@dataclass
class _STTBatchWrites:
    deadline: float
    count: int = 0
    raw_changes: dict[tuple[int, str, str | None], dict | None] = field(default_factory=dict)
    feedback_dirty: bool = False
    timer: threading.Timer | None = None


@dataclass(frozen=True)
class _EffectiveSTT:
    edit_sig: str
    queued_target: str
    queued_text: str | None
    queued_partial_texts: list[dict] | None
    settings: Mapping[str, object]
    auto: bool = False
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex, compare=False)

    def matches(self, review):
        # Text is independent of the audio edit signature and can change while queued.
        return (not (self.auto and _manual_stt_text(review))
                and _stt_edit_signature(review) == self.edit_sig
                and review.get(self.queued_target) == self.queued_text
                and (self.queued_target != "partial_text" or review.get("partial_texts") == self.queued_partial_texts))


def _stt_event(batch, relative, ordinal, queued=None):
    event = {"batch": batch.name, "batch_path": str(batch), "audio_file": relative, "ordinal": ordinal,
             "audio_sig": queued.edit_sig if queued else ""}
    if queued:
        event.update(edit_sig=queued.edit_sig, target_field=queued.queued_target, auto=bool(queued.auto))
    return event


def _mark_stt_pending(row):
    row.update(stt_pending=True, stt_task_id=uuid.uuid4().hex)


def _clear_stt_pending(row):
    row.pop("stt_pending", None)
    row.pop("stt_task_id", None)


def _preserve_auto_stt(reviews, existing_reviews, manual_raw):
    """Merge completed STT only for unchanged audio and text the user did not edit."""
    has_manual_hint = isinstance(manual_raw, (list, set))
    manual_keys = {str(x) for x in manual_raw} if has_manual_hint else set()
    for key, incoming in reviews.items():
        if not isinstance(incoming, dict):
            continue
        signature = _stt_edit_signature(incoming)
        existing = existing_reviews.get(key, {})
        # Undo can restore a signed STT snapshot after a boundary reset was saved.
        if (signature and key not in manual_keys and incoming.get("stt_edit_sig") == signature
                and (incoming.get("boundary_stt_auto") or incoming.get("partial_stt_auto"))):
            existing = incoming.copy()
        incoming.pop("language", None)
        incoming.pop("language_sig", None)
        incoming.pop("stt_edit_sig", None)
        # A full, untrimmed concatenation has an explicitly empty STT signature.
        same_edit = (isinstance(existing, dict) and (bool(signature) or existing.get("stt_edit_sig") == "")
                     and signature == _stt_edit_signature(existing))
        if signature and same_edit and existing.get("language_sig") == signature and existing.get("language"):
            incoming.update(language=existing["language"], language_sig=signature)
        valid_stt = same_edit and existing.get("stt_edit_sig", existing.get("language_sig", signature)) == signature
        for marker, fields in (("boundary_stt_auto", ("revised_text",)),
                               ("partial_stt_auto", ("partial_text", "partial_texts"))):
            marked = incoming.pop(marker, False)
            if not valid_stt:
                # Removing the marker alone would turn stale STT into a manual transcript.
                if marked:
                    for field in fields:
                        incoming.pop(field, None)
                continue
            if key in manual_keys:
                continue
            if not existing.get(marker) or not any(existing.get(field) is not None for field in fields):
                continue
            # Older clients have no manual edit list. Preserve their unmarked text.
            if not has_manual_hint and not marked and any(incoming.get(field) for field in fields):
                continue
            for field in fields:
                if field in existing:
                    incoming[field] = existing[field]
                else:
                    incoming.pop(field, None)
            incoming[marker] = True
            if existing.get("stt_edit_sig") == signature:
                incoming["stt_edit_sig"] = signature


def _segment_stt_language(row, settings):
    language = settings["stt_language"]
    if language == "auto":
        try:
            return normalize_stt_language(row.get("language") or row.get("language_code"))
        except ValueError:
            return "auto"
    return language


class StudioTranscriptionMixin:
    def _has_pending_stt(self, batch, *, include_external=False):
        if (any(key[0] == batch for key in self._pending_stt)
                or any(key[0] == batch for key in self._effective_stt_pending)):
            return True
        if not include_external:
            return False
        with review_store.stt_leases(batch) as shared:
            return bool(shared)

    def _local_stt_leases(self, batch):
        raw = {(ordinal, audio, token.task_id)
               for (root, audio), pending in self._pending_stt.items() if root == batch
               for ordinal, token in pending.items()}
        # A completed result still owns its manifest flag until the coalesced write succeeds.
        writes = self._stt_writes.get(batch)
        if writes:
            raw.update(key for key, result in writes.raw_changes.items() if result is not None)
        for ordinal, audio, task_id in raw:
            yield dict(kind="raw", ordinal=ordinal, audio_rel=audio, task_id=task_id)
        for (root, audio, ordinal), token in self._effective_stt_pending.items():
            if root == batch:
                yield dict(kind="effective", ordinal=ordinal, audio_rel=audio,
                           edit_sig=token.edit_sig, task_id=token.task_id)

    def _schedule_stt_heartbeat(self):
        if not self._stt_lease_batches or self.shutdown_requested.is_set():
            if self._stt_heartbeat is not None:
                self._stt_heartbeat.cancel()
                self._stt_heartbeat = None
        elif self._stt_heartbeat is None:
            timer = threading.Timer(60, _sb().StudioBackend._renew_stt_leases, args=(weakref.ref(self),))
            timer.daemon = True
            self._stt_heartbeat = timer
            timer.start()

    @staticmethod
    def _renew_stt_leases(owner_ref):
        owner = owner_ref()
        if owner is None:
            return
        with owner.batch_lock:
            if owner._stt_heartbeat is not threading.current_thread():
                return
            owner._stt_heartbeat = None
            for batch in tuple(owner._stt_lease_batches):
                try:
                    owner._sync_stt_leases(batch)
                except (OSError, ValueError):
                    logging.getLogger(__name__).exception("批次 %s 的转写任务续期失败", batch)
            owner._schedule_stt_heartbeat()

    def _sync_stt_leases(self, batch, *, remap=None):
        local = list(self._local_stt_leases(batch))
        if not local and batch not in self._stt_lease_batches and remap is None:
            return
        with review_store.stt_leases(batch) as leases:
            if remap is not None:
                leases[:] = [entry for entry in leases if remap(entry)]
            # Another window may have moved a surviving raw task while its result was buffered.
            positions = {entry["task_id"]: (entry["ordinal"], entry["audio_rel"]) for entry in leases
                         if entry["owner_id"] == self._stt_owner_id and entry.get("task_id")}
            leases[:] = [entry for entry in leases if entry["owner_id"] != self._stt_owner_id]
            now = time.time()
            for entry in local:
                if entry.get("task_id") in positions:
                    entry["ordinal"], entry["audio_rel"] = positions[entry["task_id"]]
                entry.update(owner_id=self._stt_owner_id, pid=_sb().os.getpid(), updated_at=now)
            leases.extend(local)
        if local:
            self._stt_lease_batches.add(batch)
        else:
            self._stt_lease_batches.discard(batch)
        self._schedule_stt_heartbeat()

    @contextmanager
    def _stt_queue_update(self, batch, *, remap=None):
        """Publish a bulk enqueue or remap once, before another window can inspect the manifest."""
        with self.batch_lock:
            if batch in self._stt_queue_edits:
                yield self._stt_queue_edits[batch]
                return
            with _batch_access(batch), ExitStack() as rollback:
                jobs = []

                def enqueue(audio, ordinal, token):
                    if isinstance(token, _RawSTT):
                        if (batch, audio) not in self._pending_stt:
                            rollback.callback(self._pending_stt.pop, (batch, audio), None)
                        pending, key = self._pending_stt.setdefault((batch, audio), {}), ordinal
                    else:
                        pending, key = self._effective_stt_pending, (batch, audio, ordinal)
                    if key in pending:
                        rollback.callback(pending.__setitem__, key, pending[key])
                    else:
                        rollback.callback(pending.pop, key, None)
                    pending[key] = token
                    jobs.append((batch, audio, ordinal, token))

                self._stt_queue_edits[batch] = enqueue
                try:
                    yield enqueue
                    if jobs or remap is not None:
                        self._sync_stt_leases(batch, remap=remap)
                finally:
                    del self._stt_queue_edits[batch]
                rollback.pop_all()
                for job in jobs:
                    self._stt_queue.put(job)

    def _active_stt_ordinals(self, batch, manifest, reviews):
        """Called with the batch locked, using the same manifest snapshot as the caller."""
        rows = manifest.get("sentences") or ()
        with review_store.stt_leases(batch) as shared:
            leases = [*shared, *self._local_stt_leases(batch)]
        raw, active = set(), set()
        for entry in leases:
            ordinal, audio = entry["ordinal"], entry["audio_rel"]
            if entry["kind"] == "raw":
                raw.add((ordinal, audio, entry.get("task_id")))
            elif (1 <= ordinal <= len(rows) and _row_audio(rows[ordinal - 1]) == audio
                  and entry["edit_sig"] == _stt_edit_signature(reviews.get(str(ordinal), {}))):
                active.add(ordinal)
        cleared = False
        for ordinal, row in enumerate(rows, 1):
            if not isinstance(row, dict) or not row.get("stt_pending"):
                continue
            if (ordinal, _row_audio(row), row.get("stt_task_id")) in raw:
                active.add(ordinal)
            else:
                row["stt_pending"] = False
                row.pop("stt_task_id", None)
                cleared = True
        if cleared:
            _sb()._atomic_json(_manifest_output_path(batch), manifest)
        return active

    def _stage_stt_change(self, batch, *, raw=None):
        writes = self._stt_writes.get(batch)
        if writes is None:
            writes = self._stt_writes[batch] = _STTBatchWrites(time.monotonic() + _sb()._STT_FLUSH_INTERVAL)
        writes.count += 1
        if raw is not None:
            ordinal, relative, task_id, result = raw
            writes.raw_changes[ordinal, relative, task_id] = result
        else:
            writes.feedback_dirty = True
        return writes

    @contextmanager
    def _stt_write(self, batch):
        with self.batch_lock:
            self._wait_for_batch_write(batch)
            with _batch_access(batch):
                yield

    def _commit_stt_changes(self, batch, writes, *, manifest_only):
        # Other windows can edit the batch during the flush interval. Only apply the
        # completed deltas to their original WAVs, never publish a cached manifest.
        with _batch_access(batch):
            manifest = self._read_manifest(batch)
            rows = manifest["sentences"]
            dirty = False
            tasks = {row["stt_task_id"]: row for row in rows if isinstance(row, dict) and row.get("stt_task_id")}
            for (ordinal, relative, task_id), result in writes.raw_changes.items():
                row = rows[ordinal - 1] if 1 <= ordinal <= len(rows) else None
                if task_id:
                    # A different window can insert, move or supersede a row while this result waits.
                    row = tasks.get(task_id)
                if not isinstance(row, dict) or not row.get("stt_pending") or row.get("stt_task_id") != task_id:
                    continue
                if _row_audio(row) != relative and not task_id:
                    continue
                if result is not None and _row_audio(row) == relative:
                    row.update(**result, whisper_text=result["text"])
                    (row.get("diagnostics") or {}).pop("llm_correction", None)
                _clear_stt_pending(row)
                dirty = True
            if dirty:
                _sb()._atomic_json(_manifest_output_path(batch), manifest)
            if writes.raw_changes:
                writes.raw_changes.clear()
                self._sync_stt_leases(batch)
            if writes.feedback_dirty and not manifest_only:
                _sb().sync_reviews(self.install_root / "logs", batch, manifest)

    def _timed_stt_flush(self, batch):
        with self.batch_lock:
            writes = self._stt_writes.get(batch)
            if writes is None or writes.timer is not threading.current_thread():
                return
            try:
                self._flush_stt_batch(batch)
            except Exception:
                # Keep the pending writes for the next result, external read or shutdown.
                logging.getLogger(__name__).exception("批次 %s 的转写结果定时保存失败", batch)

    def _flush_stt_batch(self, batch, *, force=True, manifest_only=False):
        """Called under batch_lock. External readers always force a fresh disk snapshot."""
        writes = self._stt_writes.get(batch)
        if writes is None:
            return
        pending = self._has_pending_stt(batch)
        if not writes.count:
            if not pending:
                del self._stt_writes[batch]
            return
        delay = writes.deadline - time.monotonic()
        if not force and pending and writes.count < _sb()._STT_FLUSH_COUNT and delay > 0:
            if writes.timer is None:
                # Recognition of the next sentence may block well past the deadline.
                writes.timer = threading.Timer(delay, self._timed_stt_flush, args=(batch,))
                writes.timer.daemon = True
                writes.timer.start()
            return
        if writes.raw_changes or (writes.feedback_dirty and not manifest_only):
            self._commit_stt_changes(batch, writes, manifest_only=manifest_only)
        if manifest_only:
            return
        if writes.timer is not None:
            writes.timer.cancel()
        if pending:
            self._stt_writes[batch] = _STTBatchWrites(time.monotonic() + _sb()._STT_FLUSH_INTERVAL)
        else:
            del self._stt_writes[batch]

    def _flush_all_stt_batches(self):
        # A failed write in one batch must not skip the others during shutdown.
        with ExitStack() as flushes:
            for batch in self._stt_writes:
                flushes.callback(self._flush_stt_batch, batch)

    def _finish_stt_event(self, batch, event, status, **result):
        try:
            try:
                self._flush_stt_batch(batch, force=False)
            finally:
                self._sync_stt_leases(batch)
        except Exception as exc:
            status, result = "error", {"error": str(exc)}
        self.events.publish("segment_stt", {**event, "status": status, **result})

    def _stt_selection(self):
        settings = _sb().load_settings()
        ctx = self.context
        assets = ctx.assets if ctx else {}
        model_id = settings["asr_model"]
        if model_id == "custom":
            self._asr_components(settings, settings)
            return settings, [], True
        model = ASR_BY_ID.get(model_id)
        if not model or not set(model["own_component_keys"]).issubset(assets):
            assets, _ = _sb().scan_assets(InstallLayout(self.install_root), None, quick=True)
            if ctx:
                ctx.assets = assets
            if not model_id:
                model = next((entry for entry in ASR_MODELS
                              if set(entry["own_component_keys"]).issubset(assets)), None)
        if not model:
            raise ValueError("没有可用的 ASR 模型，请安装模型或配置自定义识别引擎")
        settings.update(asr_engine=model["engine"], asr_model=model["id"], asr_model_path="")
        required = list(model["own_component_keys"])
        return settings, required, set(required).issubset(assets)

    def _stt_ffmpeg(self) -> Path:
        ffmpeg, _ = self._audio_tools()
        if not Path(ffmpeg).is_file():
            raise FileNotFoundError("未找到 FFmpeg，无法解码审听音频")
        return Path(ffmpeg)

    def _stt_available(self, selection=None) -> bool:
        ctx = self.context
        try:
            settings, _, available = selection or self._stt_selection()
            if not available:
                return False
            if settings["asr_engine"] in _DIRECT_STT_ENGINES:
                self._stt_ffmpeg()
                return True
        except (OSError, ValueError):
            return False

        python = ctx.python if ctx and ctx.python and ctx.python.is_file() else None
        if python is None:
            runtime = _sb().resolve_frozen_python(self.install_root)[0]
            if runtime.is_file():
                python = runtime
            elif not getattr(sys, "frozen", False):
                executable = Path(sys.executable)
                if executable.is_file():
                    python = executable
            if ctx and python is not None:
                ctx.python = python
        return python is not None

    def _stt_snapshot(self, settings=None):
        with self.lock:
            if settings is None:
                settings, _, _ = self._stt_selection()
            values = {name: settings.get(name, DEFAULT_SETTINGS[name]) for name in _STT_SETTING_NAMES}
            return MappingProxyType({**values, "settings_epoch": self._settings_epoch})

    def _auto_stt_snapshot(self):
        with self.lock:
            try:
                selection = self._stt_selection()
            except (OSError, ValueError):
                return None
            return self._stt_snapshot(selection[0]) if self._stt_available(selection) else None

    def _remote_stt_settings(self, settings):
        # Called under self.lock. Credentials stay in the settings store until dispatch.
        stored = _sb().load_settings()
        if (settings["settings_epoch"] < self._asr_credentials_epoch
                or not _same_api_url(settings["asr_api_base_url"], stored["asr_api_base_url"],
                                     normalize_audio_transcriptions_url)):
            raise _STTCancelled(_REMOTE_STT_CHANGED)
        return stored

    def _check_stt_request(self, settings):
        if self.shutdown_requested.is_set():
            raise _STTCancelled("工作室正在关闭，已取消转写")
        if settings["asr_engine"] == "openai_api":
            with self.lock:
                self._remote_stt_settings(settings)

    def _vulkan_paths(self, settings):
        assets = self.context.assets if self.context else _sb().scan_assets(InstallLayout(self.install_root), quick=True)[0]
        runtime_dir = assets.get("whisper_vulkan_runtime")
        runtime = Path(runtime_dir) / "whisper-server.exe" if runtime_dir else None
        if not runtime or not runtime.is_file():
            runtime = _sb().resolve_vulkan_runtime(self.install_root)
        model_path = settings.get("asr_model_path") or ""
        if not model_path and settings["asr_model"] == "whisper_turbo_vulkan":
            folder = assets.get("whisper_turbo_ggml")
            if folder:
                model_path = str(Path(folder) / "ggml-large-v3-turbo-q5_0.bin")
        return runtime, _sb().resolve_ggml_model(settings["asr_model"], model_path)

    def _bind_vulkan_job(self, proc):
        with self._vulkan_job_lock:
            previous = self._vulkan_job
            self._vulkan_job = _sb()._WorkerJob(proc)
            if previous is not None:
                previous.close()

    def _get_vulkan_server(self, settings):
        spec = self._vulkan_paths(settings)
        if self._vulkan_server is None or self._vulkan_spec != spec:
            self._stop_stt_worker()
            runtime, model = spec
            self._vulkan_server = _sb().WhisperVulkanServer(model, runtime, on_process_started=self._bind_vulkan_job)
            self._vulkan_spec = spec
        return self._vulkan_server

    def _stop_vulkan_server(self):
        with self.lock:
            server = self._vulkan_server
            self._vulkan_server = self._vulkan_spec = None
            try:
                if server is not None:
                    server.close()
            finally:
                with self._vulkan_job_lock:
                    job = self._vulkan_job
                    self._vulkan_job = None
                if job is not None:
                    job.close()

    def _start_stt_worker(self):
        python, resource, environment, preamble = _sb().resolve_frozen_python(self.install_root)
        if self.context and self.context.python:
            python = self.context.python
        if not getattr(sys, "frozen", False):
            source = Path(__file__).resolve().parent.parent
            if not python.is_file():
                python = Path(sys.executable)
            preamble += f"sys.path.insert(0, {str(source)!r}); "
            resource = source
        if self.context:
            environment.update(self.context.backend_environment(self.output_root))
        environment.pop("VOICE_EXTRACT_LLM_API_KEY", None)
        environment.pop("VOICE_EXTRACT_ASR_API_KEY", None)
        environment["PYTHONIOENCODING"] = "utf-8"
        script = preamble + "from launcher.stt_worker import main; main()"
        log_path = _sb()._plain_path(self.install_root / "logs" / "stt_worker.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if log_path.is_file() and log_path.stat().st_size >= _STT_LOG_MAX_BYTES:
            try:
                log_path.replace(log_path.with_suffix(".log.1"))
            except OSError:
                logging.getLogger(__name__).warning("STT 日志轮转失败，将继续追加到原日志", exc_info=True)
        # Popen duplicates the handle for the child, so the parent can close its copy immediately.
        with log_path.open("ab") as stderr:
            proc = subprocess.Popen([str(python), "-B", "-X", "utf8", "-u", "-c", script],
                                    cwd=resource, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=stderr, encoding="utf-8", creationflags=_sb()._NO_WINDOW)
        replies = queue.Queue()

        def read_replies():
            try:
                with proc.stdout as stream:
                    for line in stream:
                        replies.put(line)
            finally:
                replies.put(None)

        job = None
        try:
            job = _sb()._WorkerJob(proc)
            threading.Thread(target=read_replies, name="studio-stt-output", daemon=True).start()
        except Exception:
            if job:
                job.close()
            proc.kill()
            proc.wait()
            proc.stdin.close()
            proc.stdout.close()
            raise
        self._stt_proc, self._stt_job, self._stt_replies = proc, job, replies

    def _stop_stt_worker(self):
        # Called with self.lock held. The stdout reader never takes this lock.
        self._stop_vulkan_server()
        proc, job = self._stt_proc, self._stt_job
        self._stt_proc = self._stt_job = self._stt_replies = None
        if proc is None:
            return
        try:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        finally:
            job.close()

    def _wait_for_stt(self):
        self._stt_ready.wait_for(lambda: self.shutdown_requested.is_set() or (
            self._activity != "extraction" and not self._runtime_switching))
        if self.shutdown_requested.is_set():
            raise RuntimeError("工作室已关闭")

    def _request_direct_stt(self, audio, language, settings):
        language = normalize_stt_language(language)
        with self._stt_ready:
            self._wait_for_stt()
            ffmpeg = self._stt_ffmpeg()
            server = self._get_vulkan_server(settings) if settings["asr_engine"] == "whisper_vulkan" else None
        wav_bytes = _sb().audio_file_to_wav16k_bytes(Path(win_cli_path(audio)), ffmpeg)
        if server is None:
            with self._stt_ready:
                self._wait_for_stt()
                stored = self._remote_stt_settings(settings)
                api = _sb()._ASRApi(self._asr_api_settings(stored, settings))
            text, reported, _ = parse_verbose_json(api.send(wav_bytes, language))
            detected = resolve_detected_language(text, reported, forced_language=language)
        else:
            while True:
                try:
                    text, detected, _ = server.transcribe_wav_bytes(wav_bytes, language)
                    break
                except RuntimeError:
                    with self._stt_ready:
                        if server is self._vulkan_server:
                            raise
                        self._wait_for_stt()
                        server = self._get_vulkan_server(settings)
        if text:
            text = normalize_transcript_punctuation(text, detected)
        return {"text": text, "language": detected.upper()}

    def _request_stt(self, audio, language, settings):
        if settings["asr_engine"] in _DIRECT_STT_ENGINES:
            return self._request_direct_stt(audio, language, settings)
        request_id = uuid.uuid4().hex
        payload = {"id": request_id, "audio_path": str(audio), "language": language,
                   "asr_engine": settings["asr_engine"], "asr_model": settings["asr_model"],
                   "asr_model_path": settings["asr_model_path"]}
        line = json.dumps(payload) + "\n"
        failures = 0
        while True:
            proc = None
            try:
                with self._stt_ready:
                    self._wait_for_stt()
                    if self._stt_proc is None or self._stt_proc.poll() is not None:
                        self._stop_stt_worker()
                        self._start_stt_worker()
                    proc, replies = self._stt_proc, self._stt_replies
                    proc.stdin.write(line)
                    proc.stdin.flush()
                response = replies.get(timeout=120)
                if response is None:
                    raise BrokenPipeError("语音识别进程意外退出")
            except (OSError, queue.Empty) as exc:
                with self.lock:
                    if proc is not None and proc is not self._stt_proc:
                        continue  # Extraction preempted this request. Resume after it finishes.
                    self._stop_stt_worker()
                if isinstance(exc, queue.Empty):
                    raise TimeoutError("语音识别超时（120 秒）") from exc
                if proc is None or failures:
                    raise
                failures += 1
                continue
            reply = json.loads(response)
            if reply.get("id") != request_id:
                raise ValueError("语音识别响应编号不匹配")
            if not reply.get("ok"):
                raise ValueError(reply.get("error") or "语音识别失败")
            return {"text": reply["text"], "language": reply["language"]}

    def _stt_segment(self, batch, relative, ordinal, token, force: bool = False):
        event = _stt_event(batch, relative, ordinal)

        def locate(manifest):
            rows = manifest.get("sentences") or ()
            row = rows[ordinal - 1] if 0 < ordinal <= len(rows) else None
            if self._pending_stt.get((batch, relative), {}).get(ordinal) is token:
                if (isinstance(row, dict) and _row_audio(row) == relative and row.get("stt_pending")
                        and row.get("stt_task_id") == token.task_id):
                    return row
                if token.task_id:
                    self._stage_stt_change(batch, raw=(ordinal, relative, token.task_id, None))
            self.events.publish("segment_stt", {**event, "status": "cancelled"})
            return None

        with self.batch_lock, _batch_access(batch):
            if self.shutdown_requested.is_set():
                return
            manifest = self._read_manifest(batch)
            row = locate(manifest)
            if row is None:
                return
            original = _sb().read_review(batch, preserve_fields=True, manifest=manifest).get("reviews", {}).get(str(ordinal), {})
            original_revised = original.get("revised_text")
            unedited = not _stt_edit_signature(original)
            has_plain_revised = original_revised is not None and unedited
            empty_override = original_revised == "" and unedited
            auto_override = bool(original.get("boundary_stt_auto")) and unedited
            self._sync_stt_leases(batch)
            self.events.publish("segment_stt", {**event, "status": "running"})
        try:
            audio = _sb()._relative(batch, relative)
            settings = token.settings
            language = _segment_stt_language(row, settings)
            self._check_stt_request(settings)
            result = self._request_stt(audio, language, settings)
            status = "error" if "error" in result else "done"
        except _STTCancelled as exc:
            status, result = "cancelled", {"error": str(exc)}
        except Exception as exc:
            status, result = "error", {"error": str(exc)}
        with self._stt_write(batch):
            manifest = self._read_manifest(batch)
            row = locate(manifest)
            if row is None:
                return
            writes = self._stage_stt_change(batch, raw=(ordinal, relative, token.task_id,
                                                       result if status == "done" else None))
            forced_override = force and has_plain_revised
            if (empty_override or auto_override or forced_override) and "error" not in result:
                # Commit the replacement before clearing the review. Keep feedback on the batch timer.
                self._flush_stt_batch(batch, manifest_only=True)
                annotation = _sb().read_review(batch, preserve_fields=True, manifest=manifest)
                review = annotation.get("reviews", {}).get(str(ordinal), {})
                clear_auto = auto_override and review.get("boundary_stt_auto")
                if (review.get("revised_text") == original_revised and not _stt_edit_signature(review)
                        and (empty_override or clear_auto or forced_override)):
                    review.pop("revised_text", None)
                    if empty_override:
                        event["cleared_empty_override"] = True
                    else:
                        review.pop("boundary_stt_auto", None)
                        review.pop("stt_edit_sig", None)
                        event["cleared_auto_override" if clear_auto else "cleared_revised_override"] = True
                    if not review.get("label") and review.keys() <= {"ordinal", "filename", "audio_rel", "label"}:
                        del annotation["reviews"][str(ordinal)]
                    annotation["updated_at"] = time.time()
                    _sb().write_review(batch, annotation, preserve_fields=True, expected_revision=annotation.get("revision", 0))
                    writes.feedback_dirty = True
                    event["review_revision"] = annotation["revision"]
            pending = self._pending_stt[batch, relative]
            del pending[ordinal]
            if not pending:
                del self._pending_stt[batch, relative]
            self._finish_stt_event(batch, event, status, **result)

    def _transcribe_effective_audio(self, batch, relative, row, review, queued, ordinal):
        from launcher.audio_export import native_clip

        partial = review.get("label") == "partial"
        with tempfile.TemporaryDirectory(prefix="studio_stt_") as directory:
            scratch = Path(directory)
            adjusted = scratch / "adjusted.wav"
            # Boundary-only recognition can render directly to its final 16 kHz WAV.
            # For partials keep the original rate until all retained spans are known.
            try:
                source, duration, applied_left, _ = _effective_audio_source(
                    batch, row, review, _sb()._relative(batch, relative), adjusted,
                    sample_rate=None if partial else 16000, fast_clip=True)
            except ValueError as exc:
                return {"error": str(exc)}
            orig_lo, orig_hi = applied_left, applied_left + duration
            if partial:
                keeps_orig = _partial_keeps_orig(orig_lo, orig_hi, partial_intervals(row, review))
                if not keeps_orig:
                    return {"text": "", "partial_texts": [],
                            "language": row.get("language") or row.get("language_code") or "auto"}
            else:
                keeps_orig = [(orig_lo, orig_hi)]

            settings = queued.settings
            language = _segment_stt_language(row, settings)
            detected = language
            piece_texts = []
            for index, (a, b) in enumerate(keeps_orig):
                with self.batch_lock:
                    if self._effective_stt_pending.get((batch, relative, ordinal)) is not queued:
                        return None
                piece = source
                if partial or source != adjusted:
                    keep_src = (max(0.0, a - applied_left), min(duration, b - applied_left))
                    piece = scratch / f"piece_{index}.wav"
                    native_clip(source, piece, *keep_src, sample_rate=16000, normalize_level=True)
                    with self.batch_lock:
                        if self._effective_stt_pending.get((batch, relative, ordinal)) is not queued:
                            return None
                self._check_stt_request(settings)
                result = self._request_stt(piece, language, settings)
                piece_texts.append(str(result["text"] or "").strip())
                detected = result.get("language") or detected

        if not partial:
            return {"text": piece_texts[0], "language": detected}
        texts = [{"start": round(a, 4), "end": round(b, 4), "text": text}
                 for (a, b), text in zip(keeps_orig, piece_texts)]
        return {"text": " ;; ".join(piece_texts) if any(piece_texts) else "",
                "language": detected, "partial_texts": texts}

    def _stt_effective_segment(self, batch, relative, queued: _EffectiveSTT, ordinal):
        key = (batch, relative, ordinal)
        target = queued.queued_target
        event = _stt_event(batch, relative, ordinal, queued)

        def finish(status, **result):
            if self._effective_stt_pending.get(key) is not queued:
                return
            self._effective_stt_pending.pop(key, None)
            self._finish_stt_event(batch, event, status, **result)

        def current():
            # Structural edits remap queued ordinals under the same lock.
            if self._effective_stt_pending.get(key) is not queued:
                return None
            manifest = self._read_manifest(batch)
            rows = manifest["sentences"]
            annotation = _sb().read_review(batch, manifest=manifest)
            if 1 <= ordinal <= len(rows) and _row_audio(rows[ordinal - 1]) == relative:
                review = (annotation.get("reviews") or {}).get(str(ordinal), {})
                if queued.matches(review) and _sb()._relative(batch, relative).is_file():
                    return manifest, annotation, rows[ordinal - 1], review
            finish("cancelled", review_revision=annotation.get("revision", 0))
            return None

        try:
            with self.batch_lock, _batch_access(batch):
                if self.shutdown_requested.is_set():
                    return
                snapshot = current()
                if snapshot is None:
                    return
                row, review = snapshot[2:]
                self._sync_stt_leases(batch)
                self.events.publish("segment_stt", {**event, "status": "running"})

            try:
                self._check_stt_request(queued.settings)
                result = self._transcribe_effective_audio(batch, relative, row, review, queued, ordinal)
            except _STTCancelled as exc:
                with self.batch_lock:
                    finish("cancelled", error=str(exc))
                return
            except Exception as exc:
                result = {"error": str(exc)}
            if result is None:
                with self.batch_lock:
                    finish("cancelled")
                return
            with self._stt_write(batch):
                latest = current()
                if latest is None:
                    return
                if "error" in result:
                    finish("error", **result)
                    return
                manifest, annotation, _, review = latest
                review[target] = result["text"]
                review.update(language=result.get("language"), language_sig=queued.edit_sig, stt_edit_sig=queued.edit_sig)
                if target == "partial_text":
                    review.update(partial_texts=result["partial_texts"], partial_stt_auto=True)
                else:
                    review["boundary_stt_auto"] = True
                annotation["updated_at"] = time.time()
                _sb().write_review(batch, annotation, expected_revision=annotation.get("revision", 0))
                self._stage_stt_change(batch)
                finish("done", review_revision=annotation["revision"], language_sig=queued.edit_sig,
                       stt_edit_sig=queued.edit_sig, **result)
        except Exception as exc:
            # Failure to read or atomically save the annotation must also end
            # this task, without clearing a newer edit queued in the meantime.
            with self.batch_lock:
                finish("error", error=str(exc))

    def _consume_stt(self):
        while True:
            task = self._stt_queue.get()
            try:
                if task is None:
                    return
                batch, relative, ordinal, token = task
                if self.shutdown_requested.is_set():
                    with self.batch_lock:
                        self._cancel_stt_queue()
                    return
                with self.batch_lock:
                    self._running_stt = token
                if isinstance(token, _RawSTT):
                    key = (batch, relative)
                    with self.batch_lock:
                        if self._pending_stt.get(key, {}).get(ordinal) is not token:
                            continue
                    try:
                        self._stt_segment(batch, relative, ordinal, token, force=token.force)
                    finally:
                        with self.batch_lock:
                            pending = self._pending_stt.get(key, {})
                            if not self.shutdown_requested.is_set() and pending.get(ordinal) is token:
                                pending.pop(ordinal)
                                if not pending:
                                    del self._pending_stt[key]
                                self._cancel_raw_write(batch, relative, ordinal, token)
                                self._flush_stt_batch(batch, force=False)
                                self._sync_stt_leases(batch)
                else:
                    self._stt_effective_segment(batch, relative, token, ordinal)
            except Exception as exc:
                event = _stt_event(batch, relative, ordinal, token if isinstance(token, _EffectiveSTT) else None)
                self.events.publish("segment_stt", {**event, "status": "error", "error": str(exc)})
            finally:
                with self.batch_lock:
                    self._running_stt = None
                self._stt_queue.task_done()

    def _cancel_remote_stt(self, epoch):
        def obsolete(token):
            return (token is not self._running_stt and token.settings["asr_engine"] == "openai_api"
                    and token.settings["settings_epoch"] < epoch)

        def notify(event):
            self.events.publish("segment_stt", {**event, "status": "cancelled", "error": _REMOTE_STT_CHANGED})

        with self.batch_lock:
            changed = set()
            for (batch, relative), pending in list(self._pending_stt.items()):
                for ordinal, token in list(pending.items()):
                    if obsolete(token):
                        del pending[ordinal]
                        self._stage_stt_change(batch, raw=(ordinal, relative, token.task_id, None))
                        changed.add(batch)
                        notify(_stt_event(batch, relative, ordinal))
                if not pending:
                    del self._pending_stt[batch, relative]
            for key, token in list(self._effective_stt_pending.items()):
                if obsolete(token):
                    del self._effective_stt_pending[key]
                    changed.add(key[0])
                    notify(_stt_event(*key, token))
            for batch in changed:
                with _batch_access(batch):
                    self._flush_stt_batch(batch)
                    self._sync_stt_leases(batch)

    def _cancel_raw_write(self, batch, relative, ordinal, token):
        writes = self._stt_writes.get(batch)
        if writes is None or (ordinal, relative, token.task_id) not in writes.raw_changes:
            self._stage_stt_change(batch, raw=(ordinal, relative, token.task_id, None))

    def _cancel_stt_queue(self):
        """Drop queued work under batch_lock and clear owned flags in the same writes as completed results."""
        while True:
            try:
                self._stt_queue.get_nowait()
            except queue.Empty:
                break
            self._stt_queue.task_done()
        for (batch, relative), pending in self._pending_stt.items():
            for ordinal, token in pending.items():
                self._cancel_raw_write(batch, relative, ordinal, token)
        self._pending_stt.clear()
        self._effective_stt_pending.clear()
        for batch in tuple(self._stt_lease_batches):
            try:
                self._sync_stt_leases(batch)
            except (OSError, ValueError):
                # Let shutdown stop the worker even if a lease file is temporarily unavailable.
                logging.getLogger(__name__).exception("批次 %s 的转写任务清理失败", batch)

    def _ensure_stt_consumer(self):
        if self._stt_thread is None:
            self._stt_thread = threading.Thread(target=self._consume_stt, name="studio-stt", daemon=True)
            self._stt_thread.start()

    def _queue_raw_stt(self, batch, relative, ordinal, force: bool = False, *, settings=None, task_id=None):
        with self._stt_queue_update(batch) as enqueue:
            if self.shutdown_requested.is_set():
                self._stage_stt_change(batch, raw=(ordinal, relative, task_id, None))
                return
            pending = self._pending_stt.get((batch, relative), {}).get(ordinal)
            if pending is None or (force and not pending.force) or pending.task_id != task_id:
                enqueue(relative, ordinal, _RawSTT(settings or self._stt_snapshot(), force, task_id))

    def _enqueue_stt(self, batch, rows, force: bool = False, *, settings=None):
        # Segment edits and close() serialize queue producers under batch_lock.
        if not rows:
            return
        settings = settings or self._auto_stt_snapshot()
        if settings is None or self.shutdown_requested.is_set():
            with _batch_access(batch):
                manifest = self._manifest(batch)
                for ordinal, row in rows:
                    _clear_stt_pending(manifest["sentences"][ordinal - 1])
                    _clear_stt_pending(row)
                _sb()._atomic_json(_manifest_output_path(batch), manifest)
            return
        with self._stt_queue_update(batch):
            self._ensure_stt_consumer()
            for ordinal, row in rows:
                self._queue_raw_stt(batch, _row_audio(row), ordinal, force=force, settings=settings,
                                    task_id=row.get("stt_task_id"))

    def _enqueue_effective_stt(self, batch, relative, ordinal, edit_sig, review=None, *, auto=False, settings=None) -> bool:
        if review is None:
            review = (_sb().read_review(batch).get("reviews") or {}).get(str(ordinal), {})
        if auto and _manual_stt_text(review):
            return False
        target = "partial_text" if review.get("label") == "partial" else "revised_text"
        partial_texts = copy.deepcopy(review.get("partial_texts")) if target == "partial_text" else None
        queued = _EffectiveSTT(edit_sig, target, review.get(target), partial_texts, settings or self._stt_snapshot(), auto)
        return self._schedule_effective_stt(batch, relative, ordinal, queued)

    def _schedule_effective_stt(self, batch, relative, ordinal, queued: _EffectiveSTT) -> bool:
        key = (batch, relative, ordinal)
        with self._stt_queue_update(batch) as enqueue:
            if self.shutdown_requested.is_set() or self._effective_stt_pending.get(key) == queued:
                return False
            self._ensure_stt_consumer()
            enqueue(relative, ordinal, queued)
            return True

    def _remap_stt(self, batch, sentences, mapping, annotation, manual=()):
        """Rebind surviving work after a committed edit. Remove old keys before reusing ordinals."""
        reviews = annotation.get("reviews") or {}
        moved = []

        def destination(ordinal):
            index = mapping.get(ordinal) if mapping is not None else ordinal
            if index is None or not 1 <= index <= len(sentences):
                return None, None
            return index, _row_audio(sentences[index - 1])

        def cancel(relative, ordinal, queued=None):
            event = _stt_event(batch, relative, ordinal, queued)
            self.events.publish("segment_stt", {**event, "status": "cancelled",
                                                "review_revision": annotation.get("revision", 0)})

        def remap_lease(entry):
            index, audio = destination(entry["ordinal"])
            if not audio:
                return False
            if entry["kind"] == "raw":
                row = sentences[index - 1]
                if not row.get("stt_pending") or row.get("stt_task_id") != entry.get("task_id"):
                    return False
            elif str(index) in manual or _stt_edit_signature(reviews.get(str(index), {})) != entry["edit_sig"]:
                return False
            entry.update(ordinal=index, audio_rel=audio)
            return True

        for (root, relative), pending in list(self._pending_stt.items()):
            if root != batch:
                continue
            for ordinal, token in list(pending.items()):
                index, audio = destination(ordinal)
                if (audio and sentences[index - 1].get("stt_pending")
                        and sentences[index - 1].get("stt_task_id") == token.task_id):
                    if (index, audio) == (ordinal, relative):
                        continue
                    moved.append((audio, index, token))
                else:
                    cancel(relative, ordinal)
                pending.pop(ordinal)
            if not pending:
                del self._pending_stt[root, relative]
        for key, queued in list(self._effective_stt_pending.items()):
            root, relative, ordinal = key
            if root != batch:
                continue
            index, audio = destination(ordinal)
            item = reviews.get(str(index), {})
            if audio and str(index) not in manual and isinstance(item, dict) and queued.matches(item):
                if (index, audio) == (ordinal, relative):
                    continue
                moved.append((audio, index, queued))
            else:
                cancel(relative, ordinal, queued)
            del self._effective_stt_pending[key]
        with self._stt_queue_update(batch, remap=remap_lease):
            for audio, index, queued in moved:
                if isinstance(queued, _RawSTT):
                    self._queue_raw_stt(batch, audio, index, force=queued.force, settings=queued.settings,
                                        task_id=queued.task_id)
                else:
                    self._schedule_effective_stt(batch, audio, index, queued)
            self._flush_stt_batch(batch, force=False)

    def _ensure_batch_transcribable(self, batch):
        with self.lock:
            if self._activity == "extraction" and self._active_extraction_batch == batch.resolve():
                raise ValueError("当前批次正在提取中，请等待提取完成后再补跑语音识别")
        self._ensure_batch_editable(batch, ordinal_write=True)

    def transcribe_batch_segments(self, identifier, data):
        with self._locked_batch(identifier) as batch:
            self._ensure_batch_transcribable(batch)
        auto = data.get("auto") is True
        force = data.get("force") is True and not auto
        if auto:
            settings = self._auto_stt_snapshot()
            if settings is None:
                return {"started": False, "queued": 0, "ordinals": [], "reason": "stt_unavailable"}
        else:
            with self.lock:
                selected_settings, required, available = self._stt_selection()
                settings = self._stt_snapshot(selected_settings)
            direct = settings["asr_engine"] in _DIRECT_STT_ENGINES
            if not direct or not available:
                check = self._check_runtime_and_components(
                    required, suggested_install_keys=required, requires_python=not direct,
                    reason="台词识别需要先安装 STT 语音识别组件")
                if check is not None:
                    return check
            if direct:
                self._stt_ffmpeg()
        speaker = data.get("speaker_label_filter") or data.get("speaker")
        speaker = speaker.strip() if isinstance(speaker, str) else ""
        # Only legacy requests without a scope use a speaker name as the unassigned sentinel.
        scope = str(data.get("scope") or ("missing_unassigned" if speaker == "__remaining__" else "missing_target"))
        if scope not in {"current", "missing_target", "all_missing", "missing_unassigned"}:
            raise ValueError("未知台词识别范围")
        remaining = scope == "missing_unassigned"
        if scope != "missing_target":
            speaker = ""
        selected = None
        if "ordinals" in data:
            values = _sb()._list(data["ordinals"], "ordinals")
            if any(type(i) is not int or i < 1 for i in values):
                raise ValueError("ordinals 必须全部为正整数")
            selected = set(values)
        current = None
        if scope == "current":
            try:
                current = int(data.get("ordinal"))
            except (TypeError, ValueError):
                raise ValueError("请选择当前句") from None
        with self._stt_queue_update(batch):
            if self.shutdown_requested.is_set():
                raise _sb().BusyError("工作室正在关闭")
            self._ensure_batch_transcribable(batch)
            manifest = self._manifest(batch)
            reviews = _sb().read_review(batch, manifest=manifest).get("reviews") or {}
            active = self._active_stt_ordinals(batch, manifest, reviews)
            queued, ordinals = [], []
            for ordinal, row in enumerate(manifest["sentences"], 1):
                if not isinstance(row, dict) or not row.get("audio_file"):
                    continue
                relative = _row_audio(row)
                if selected is not None and ordinal not in selected:
                    continue
                if current is not None and current != ordinal:
                    continue
                if remaining and (_speaker(row) or not _is_remaining_sentence(row)):
                    continue
                if speaker and _speaker(row) != speaker:
                    continue
                review = reviews.get(str(ordinal), {})
                if auto and _manual_stt_text(review):
                    if current is not None:
                        return {"started": False, "queued": 0, "ordinals": [], "reason": "manual_text"}
                    continue
                if ordinal in active:
                    if current is not None:
                        return {"started": False, "queued": 0, "ordinals": [], "reason": "stt_pending"}
                    continue
                edit_sig = _stt_edit_signature(review)
                if current is None:
                    if (force or scope == "missing_target" or remaining) and review.get("label") in _sb()._REASSIGN_LABELS:
                        continue
                    if not force:
                        if review.get("label") == "partial":
                            texts = (review.get("partial_text"),)
                        elif edit_sig or review.get("revised_text") is not None:
                            texts = (review.get("revised_text"),)
                        else:
                            texts = (row.get("text"), row.get("whisper_text"))
                        if any(str(text or "").strip() for text in texts):
                            continue
                if not _sb()._relative(batch, relative).is_file():
                    continue
                if edit_sig:
                    enqueued = self._enqueue_effective_stt(batch, relative, ordinal, edit_sig, review,
                                                           auto=auto, settings=settings)
                    if current is None and not enqueued:
                        continue
                elif current is not None and auto:
                    return {"started": False, "queued": 0, "ordinals": [], "reason": "no_edit"}
                else:
                    _mark_stt_pending(row)
                    queued.append((ordinal, row))
                ordinals.append(ordinal)
                if current is not None:
                    break
            if current is not None and not ordinals:
                raise ValueError("当前句不存在或缺少音频")
            if queued:
                _sb()._atomic_json(_manifest_output_path(batch), manifest)
                self._enqueue_stt(batch, queued, force=force or (current is not None and not auto), settings=settings)
            return {"started": True, "queued": len(ordinals), "ordinals": ordinals}

    @staticmethod
    def _llm_settings(data=None):
        settings = _sb().load_settings()
        overrides = data or {}
        base_url = str(overrides.get("base_url") or settings["llm_base_url"]).strip()
        model = str(overrides.get("model") or settings["llm_model"]).strip()
        key = str(overrides.get("api_key") or "").strip()
        if not key and base_url and not _same_api_url(base_url, settings["llm_base_url"], normalize_chat_completions_url):
            raise ValueError("接口地址已变更，请重新填写 API Key 后再测试")
        key = key or settings["llm_api_key"].strip()
        if not base_url or not key or not model:
            raise ValueError("请先配置 LLM 接口地址、模型名称和 API Key")
        normalize_chat_completions_url(base_url)
        if len(key) >= 8 and (_contains_api_key(base_url, (key,)) or _contains_api_key(model, (key,))):
            raise ValueError("接口地址和模型名称不能包含 API Key")
        return dict(base_url=base_url, model=model, api_key=key)

    def test_llm(self, data):
        return _sb().test_llm_connection(**self._llm_settings(data))

    def correct_batch_with_llm(self, identifier, data):
        with self._locked_batch(identifier) as batch:
            self._ensure_batch_editable(batch, ordinal_write=True)
        config = self._llm_settings()
        scope = str(data.get("scope") or "all")
        if scope not in {"all", "current", "unreviewed", "speaker"}:
            raise ValueError("未知纠偏范围")
        speaker = str(data.get("speaker") or "").strip()
        if scope == "speaker" and not speaker:
            raise ValueError("请选择待纠偏的说话人")
        current = None
        if scope == "current":
            try:
                current = int(data.get("ordinal"))
            except (TypeError, ValueError):
                raise ValueError("请选择当前句") from None
        subtitle = None
        if data.get("subtitle_path"):
            subtitle = _sb()._path(data["subtitle_path"]).resolve(strict=True)
            if not subtitle.is_file() or subtitle.suffix.lower() not in SUBTITLE_SUFFIXES:
                raise ValueError("字幕仅支持 ASS、SSA、SRT、VTT")

        def source_text(row, review):
            if review.get("label") == "partial":
                return str(review.get("partial_text") or "")
            if review.get("revised_text") is not None:
                return str(review["revised_text"])
            if _stt_edit_signature(review):
                return ""  # A correction of the old whole sentence is not a transcript of the new cut.
            return str(row.get("text") or row.get("whisper_text") or "")

        def part_count(value):
            parts = value.replace("；；", ";;").split(";;")
            return len(parts) if len(parts) > 1 else len(value.splitlines())

        def selected(ordinal, row, review):
            if scope == "current":
                return ordinal == current
            if scope == "speaker":
                return _speaker(row) == speaker
            if scope == "unreviewed":
                return not review.get("label")
            return True

        def run(report):
            with self.batch_lock, _batch_access(batch):
                self._ensure_batch_editable(batch, ordinal_write=True)
                manifest = self._manifest(batch)
                annotation = _sb().read_review(batch, manifest=manifest)
                reviews = annotation.get("reviews", {})
                rows = _reviewable_segments(batch, manifest)

            def timeline(row):
                diag = row.get("diagnostics")
                if row.get("is_merged_clip") or (isinstance(diag, dict) and diag.get("is_merged_clip")):
                    return None
                media = _sb()._edit_source_media(row, manifest)
                # Older manifests may identify an episode without storing its original path.
                if media:
                    return Path(media)
                return row.get("target_index"), row.get("target") or row.get("episode")

            # Calibration needs speech outside the correction scope, including unreviewed rows.
            spans = defaultdict(list)
            for row in manifest["sentences"]:
                if not isinstance(row, dict):
                    continue
                media = timeline(row)
                a, b = _finite_number(row.get("start")), _finite_number(row.get("end"))
                if media is not None and a is not None and b is not None and b > a:
                    spans[media].append(TimeSpan(a, b))

            def load_index(media):
                path = subtitle
                if path is None and isinstance(media, Path) and media.is_file():
                    path = discover_subtitle_for_target(media)
                if not path:
                    return None
                try:
                    guide = SubtitleGuide.load(path)
                    guide.calibrate(spans[media])
                    status = guide.report.get("status")
                    if subtitle is not None and status == "timeline_mismatch":
                        report(0, "指定字幕与源媒体时间轴不匹配，已保留片段原有的字幕上下文")
                        return None
                    return SubtitleContextIndex(
                        guide, allow_uncalibrated=subtitle is not None and status == "insufficient_anchors")
                except (OSError, ValueError):
                    if subtitle is not None:
                        raise
                    report(0, "同目录字幕无法读取，继续仅按原文纠偏")
                    return None

            guides = {}
            originals = {}
            items = []
            skipped_untranscribed = 0
            for ordinal, row, _clip, relative in rows:
                review = reviews.get(str(ordinal), {})
                if not selected(ordinal, row, review):
                    continue
                start = float(row.get("start") or 0)
                end = float(row.get("end") or 0)
                text = source_text(row, review)
                if _stt_edit_signature(review) and not text.strip():
                    skipped_untranscribed += 1
                    continue
                diagnostics = row.get("diagnostics")
                context = diagnostics.get("subtitle_context") if isinstance(diagnostics, dict) else None
                if not isinstance(context, dict):
                    context = None
                media = timeline(row)
                if media is not None and text and (subtitle is not None or not context):
                    if media not in guides:
                        guides[media] = load_index(media)
                    if guides[media] is not None:
                        context = guides[media].context(start, end)
                originals[ordinal] = (relative, start, end, text, review.get("revised_text"), _stt_edit_signature(review))
                items.append(dict(id=ordinal, text=text, start=start, end=end,
                                  language=edited_language(review) or row.get("language") or row.get("language_code") or "auto",
                                  subtitle_context=context))
            if not items and not skipped_untranscribed and scope == "current":
                raise ValueError("当前句不存在或缺少音频")
            if not items:
                return {"batch": batch.name, "total_count": skipped_untranscribed, "updated_count": 0,
                        "unchanged_count": 0, "skipped_count": skipped_untranscribed, "failed_batches": 0,
                        "errors": [], "subtitle_used": 0, "reviews": reviews, "review_revision": annotation.get("revision", 0)}
            result = _sb().correct_transcripts_with_llm(items, progress=report, **config)
            with self.batch_lock, _batch_access(batch):
                self._ensure_batch_editable(batch, ordinal_write=True)
                latest = self._manifest(batch)
                annotation = _sb().read_review(batch, preserve_fields=True, manifest=latest)
                reviews = annotation.setdefault("reviews", {})
                live = {ordinal: (row, clip, relative) for ordinal, row, clip, relative in _reviewable_segments(batch, latest)}
                active = self._active_stt_ordinals(batch, latest, reviews)
                for ordinal, correction in result["corrections"].items():
                    if not correction["changed"]:
                        continue
                    key = str(ordinal)
                    review = reviews.get(key, {})
                    if ordinal in live:
                        row, clip, relative = live[ordinal]
                        identity = (relative, float(row.get("start") or 0), float(row.get("end") or 0),
                                    source_text(row, review), review.get("revised_text"), _stt_edit_signature(review))
                        partial = review.get("label") == "partial"
                        after = correction["after"]
                        if (identity == originals[ordinal] and selected(ordinal, row, review)
                                and ordinal not in active
                                and (not partial or part_count(after) == part_count(review["partial_text"]))):
                            updated = {**review, "ordinal": ordinal, "filename": clip.name, "audio_rel": relative}
                            updated.pop("stt_edit_sig", None)
                            if partial:
                                updated["partial_text"] = after
                                updated.pop("partial_stt_auto", None)
                                updated.pop("partial_texts", None)
                            else:
                                updated["revised_text"] = after
                                updated.pop("boundary_stt_auto", None)
                            reviews[key] = updated
                            continue
                    result["updated_count"] -= 1
                    result["skipped_count"] += 1
                if result["updated_count"]:
                    annotation.update(version="2.0", batch_id=batch.name, updated_at=time.time())
                    annotation.setdefault("reviewer", "desktop_user")
                    _sb().write_review(batch, annotation, preserve_fields=True, expected_revision=annotation.get("revision", 0))
                    self._remap_stt(batch, latest["sentences"], None, annotation)
                    _sb().sync_reviews(self.install_root / "logs", batch, latest, reviews)
            return {"batch": batch.name, "total_count": len(items) + skipped_untranscribed,
                    "updated_count": result["updated_count"], "unchanged_count": result["unchanged_count"],
                    "skipped_count": result["skipped_count"] + skipped_untranscribed,
                    "failed_batches": result["failed_batches"], "errors": result["errors"],
                    "subtitle_used": sum(entry["used_subtitle"] for entry in result["corrections"].values()),
                    "reviews": reviews, "review_revision": annotation.get("revision", 0)}

        return self._background_task("llm_correction", "llm_correction_progress", run,
                                     batch=batch.name, batch_path=str(batch))

    test_llm_api = test_llm
    llm_correct_batch = correct_batch_with_llm
