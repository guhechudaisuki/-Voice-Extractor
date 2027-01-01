"""Installation, runtime selection, extraction workers, updates and shutdown."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import asdict
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from typing import Sequence

from extractor.asr_backend import detect_local_asr_engine
from extractor.languages import STT_LANGUAGE_CATALOG, normalize_stt_language
from extractor.llm_correction import normalize_chat_completions_url
from extractor.subtitles import SUBTITLE_SUFFIXES
from extractor.types import new_batch_id
from extractor.vocal_separator import validate_vocal_separator
from launcher import corpus_worker
from launcher.app_updater import APP_BUILD, format_bytes
from launcher.desktop_bootstrap import (
    APP_VERSION, ASR_BY_ID, ASR_MODELS, COMPONENTS, FEATURE_GROUPS, InstallLayout, MODULE_PACKAGES,
    VOCAL_SEPARATOR_BY_ID, VOCAL_SEPARATOR_MODELS,
    components_ready, CUDA_OFFICIAL_URL, PYTORCH_OFFICIAL_URL, PYTHON_DOWNLOAD_MB, PYTHON_PORTABLE_TORCH_MB,
    expand_selected_components, python_free_selection,
)
from launcher.desktop_settings import DEFAULT_SETTINGS
from launcher.runtime_profile import PROFILE_CU118, PROFILE_CU128, runtime_driver_warning
from launcher.studio_batches import _batch_access, _sb
from launcher.studio_preferences import _api_secrets, _contains_api_key, _job_has_credentials


class _JobLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
        ("flags", wintypes.DWORD), ("min_working_set", ctypes.c_size_t),
        ("max_working_set", ctypes.c_size_t), ("active_processes", wintypes.DWORD),
        ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("basic", _JobLimits), ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]


class _WorkerJob:
    """A private kill-on-close job for one worker and its ffmpeg/model descendants."""
    def __init__(self, process):
        self.handle = None
        if _sb().os.name != "nt":
            return
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        self.kernel = kernel
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = _ExtendedLimits()
        info.basic.flags = 0x2000
        if not (kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info))
                and kernel.AssignProcessToJobObject(self.handle, int(process._handle))):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def close(self):
        if self.handle is not None:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


class StudioRuntimeMixin:
    def _activity_state(self):
        return {"activity": self._activity or self._corpus_activity,
                "export_activity": self._corpus_activity,
                "export_progress": self._task_state.get("export_progress")}

    def bootstrap_state(self):
        with self.lock:
            root, ctx, scan = self.install_root, self.context, self.inspection
            if "component_rows" not in scan:
                quick = _sb().quick_component_snapshot(root, ctx.python if ctx else None)
                self.inspection = scan = {**quick, **scan}
            runtime = scan.get("runtime") or {}
            gpu = scan.get("nvidia") or {}
            version = _sb().local_version_info(root)
            state = {
                "version": version.get("version", APP_VERSION), "build": version.get("build", APP_BUILD),
                "status": "ready" if ctx else "needs_setup", "install_root": str(root),
                "python": str((ctx.python if ctx else scan.get("python") or scan.get("any_python")) or ""),
                "installed_assets": sorted(ctx.assets if ctx else scan.get("assets") or {}),
                "partial_install": bool(ctx and (ctx.python is None or not components_ready(ctx.assets))),
                "runtime": runtime, "gpu": gpu, "cuda": runtime.get("cuda_build") or gpu.get("cuda_toolkit"),
                "cuda_url": CUDA_OFFICIAL_URL, "pytorch_url": PYTORCH_OFFICIAL_URL,
                "directories": {"output": str(self.output_root), "work": str(root / "work"),
                                "logs": str(root / "logs"), "seeds": str(root / "seeds")},
                "inspection": scan, "settings": self.get_settings(), "tasks": dict(self._task_state),
                "stt_languages": STT_LANGUAGE_CATALOG, **self._activity_state(),
            }
        compat = scan.get("runtime_compat")
        if not compat:
            compat = self._inspect_runtime(root)
            if compat:
                with self.lock:
                    if self.install_root == root and self.inspection is scan:
                        self.inspection["runtime_compat"] = compat
        state["runtime_compat"] = compat
        return state

    @staticmethod
    def _inspect_runtime(root):
        try:
            return _sb().inspect_installed_runtime(root)
        except Exception:
            logging.getLogger(__name__).warning("无法读取运行库兼容性信息", exc_info=True)
            return {}

    @staticmethod
    def _runtime_profile(value):
        profile = str(value or "").strip() or None
        if profile not in (None, "auto", PROFILE_CU118, PROFILE_CU128):
            raise ValueError("运行库版本仅支持 auto、cu118 或 cu128")
        return profile

    def bootstrap(self, action, data):
        root = _sb()._path(data.get("install_root") or self.install_root).resolve()
        mode = data.get("mode", "portable")
        runtime_profile = self._runtime_profile(data.get("runtime_profile")) if action == "install" else None
        selection_keys = ("selected_groups", "component_keys", "asr_models", "vocal_separator_models")
        selection = {key: _sb()._list(data[key], key) for key in selection_keys if action == "install" and key in data}
        models = selection.get("asr_models") or []
        if any(not isinstance(model_id, str) or model_id not in ASR_BY_ID for model_id in models):
            raise ValueError("未知 ASR 模型")
        vocal_models = selection.get("vocal_separator_models") or []
        if any(not isinstance(model_id, str) or model_id not in VOCAL_SEPARATOR_BY_ID for model_id in vocal_models):
            raise ValueError("未知人声分离模型")
        zero_entry = (selection.get("selected_groups") == [] and "component_keys" not in selection
                      and not models and not vocal_models)
        def run(report):
            if action == "scan":
                inspection = _sb().inspect_installation(root, reporter=report)
                if inspection["ready"]:
                    context = _sb().finalize_inspected_context(root, inspection, report)
                else:
                    layout = InstallLayout(root)
                    context = None
                    cached = _sb().load_cached_context(root)
                    if cached and (cached.python is None or not components_ready(cached.assets)
                                   or (layout.settings_path.is_file()
                                       and _sb()._read_dict(layout.settings_path).get("partial_install") is True)):
                        cached.python = inspection.get("python") or inspection.get("any_python") or cached.python
                        cached.assets = dict(inspection["assets"])
                        context = cached
            else:
                if mode in ("portable", "python", "resources") and not zero_entry:
                    self._pause_runtime_worker()
                if mode == "portable":
                    context = _sb().prepare_portable_context(root, report, runtime_profile=runtime_profile, **selection)
                elif mode in ("python", "resources"):
                    python = (_sb().install_python_runtime(root, report, runtime_profile=runtime_profile)
                              if mode == "python" and not zero_entry
                              and not python_free_selection(expand_selected_components(**selection)) else None)
                    context = _sb().prepare_context(root, python, report, runtime_profile=runtime_profile, **selection)
                else:
                    raise ValueError("未知安装方式")
                inspection = _sb().inspect_installation(root, preferred_python=context.python, reporter=report)
                asr_keys = {key for model in ASR_MODELS for key in model["own_component_keys"]}
                requested_keys = set(selection.get("component_keys") or ())
                if (not selection or "stt" in (selection.get("selected_groups") or ())
                        or models or requested_keys & asr_keys):
                    self._select_installed_asr(context.assets, models[0] if len(models) == 1 else None)
            # Expose simple JSON, including the human-readable missing component rows.
            scan = {k: v for k, v in inspection.items() if k != "missing"}
            scan["missing"] = [item.key for item in inspection.get("missing", [])]
            with self.lock:
                if self.install_root != root:
                    self._stop_stt_worker()
                    self.output_root = root / "output"
                self.context, self.install_root, self.inspection = context, root, scan
                self._verified_python = None
                if action == "install":
                    self._discard_update_plans(root)
            result = {"status": "ready" if context else "needs_setup"}
            if zero_entry:
                result["zero_model_entry"] = True
            return result
        return self._background_task(action, "bootstrap_progress", run)

    def _select_installed_asr(self, assets, preferred=None):
        with self.lock:
            settings = _sb().load_settings()
            current = settings["asr_model"]
            if current == "custom":
                return
            installed = [model for model in ASR_MODELS if set(model["component_keys"]).issubset(assets)]
            if any(model["id"] == current for model in installed):
                return
            selected = next((model for model in installed if not preferred or model["id"] == preferred), None)
            if selected:
                settings.update(asr_engine=selected["engine"], asr_model=selected["id"], asr_model_path="")
            elif not installed and current:
                settings.update(asr_model="", asr_engine="auto")
            else:
                return
            _sb().save_settings(settings)
            self._settings_epoch += 1
            self._stop_stt_worker()

    def remove_asr_model(self, data):
        model_id = str(data.get("model_id") or "")
        if model_id not in ASR_BY_ID:
            raise ValueError("未知 ASR 模型")
        return self._remove_models(_sb().uninstall_asr_model, model_id)

    def remove_vocal_separator_model(self, data):
        model_id = str(data.get("model_id") or "")
        model = VOCAL_SEPARATOR_BY_ID.get(model_id)
        if not model:
            raise ValueError("未知人声分离模型")
        if not model["removable"]:
            raise ValueError("UVR5 HP2 是默认人声分离模型，不能单独卸载")
        return self._remove_models(_sb().uninstall_vocal_separator_model, model_id)

    def remove_model_group(self, data):
        group_key = str(data.get("group_key") or "")
        if group_key not in {"diarize", "target_extract", "all_models"}:
            raise ValueError("未知模型组件组")
        return self._remove_models(_sb().uninstall_model_group, group_key)

    def _remove_models(self, uninstall, key):
        with self._stt_ready:
            self._require_runtime_idle()
            self._claim("remove_model")
            root = self.install_root
        try:
            self._pause_runtime_worker()
            result = uninstall(root, key)
            scan = _sb().quick_component_snapshot(root, self.context.python if self.context else None)
            assets = {key: Path(value) for key, value in scan["assets"].items()}
            with self.lock:
                inspection = {**scan, **self.inspection}
                for field in ("assets", "missing", "component_rows", "feature_groups", "asr_models",
                              "vocal_separator_models", "model_missing_mb", "ready"):
                    inspection[field] = scan[field]
                inspection["missing_mb"] = inspection["model_missing_mb"] + inspection["runtime_missing_mb"]
                self.inspection = inspection
                if self.context:
                    self.context.assets = assets
                if key not in VOCAL_SEPARATOR_BY_ID:
                    self._select_installed_asr(assets)
                if key in VOCAL_SEPARATOR_BY_ID or key == "all_models":
                    settings = _sb().load_settings()
                    current = VOCAL_SEPARATOR_BY_ID.get(settings["vocal_separator_model"])
                    if (current and current["removable"] and key in (current["id"], "all_models")
                            and current["component_key"] not in assets):
                        settings["vocal_separator_model"] = "uvr_hp2"
                        _sb().save_settings(settings)
            return {**result, "inspection": inspection}
        finally:
            with self._stt_ready:
                self._runtime_switching = False
                self._activity = None
                self._stt_ready.notify_all()

    def _resume_info(self, batch):
        state_path = _sb()._relative(batch, "batch_state.json")
        if not state_path.is_file():
            return None
        state = _sb()._read_dict(state_path)
        if state.get("status") == "completed" or not state.get("targets"):
            return None
        return {"name": batch.name, "path": str(batch), "mtime": state_path.stat().st_mtime,
                "completed": len(state.get("completed_indexes") or ()), "total": len(state["targets"])}

    def jobs_state(self):
        with self.lock:
            state = {**self._job, "rows": list(self._job["rows"]), "logs": list(self._logs),
                     **self._activity_state(), "rejected_count": self._job_rejected_count,
                     "completed_episodes": list(self._job_completed_episodes)}
            root = self.output_root
        incomplete = []
        for path in root.glob("*/batch_state.json"):
            try:
                batch = self._batch_dir(path.parent.name, root)
                info = self._resume_info(batch)
                if info:
                    incomplete.append(info)
            except (OSError, ValueError):
                continue
        state["incomplete"] = sorted(incomplete, key=lambda r: r["mtime"], reverse=True)
        return state

    @staticmethod
    def _archive_only(batch, state):
        if state.get("status") != "finalizing":
            return False

        # The worker owns any journal replay and the full sentence/fingerprint checks.
        count = state.get("target_count")
        archive_ok = (state.get("archive_ready") is True or count == 1
                      or (state.get("mode") or "single") not in ("zero_ref", "target_plus_all"))
        targets, done = state.get("targets"), state.get("completed_indexes")
        if (type(count) is not int or count < 1 or not isinstance(targets, list) or len(targets) != count
                or any(not isinstance(target, str) or not target for target in targets)
                or not isinstance(done, list) or len(done) != count
                or any(type(idx) is not int or idx != i for i, idx in enumerate(done, 1))
                or not archive_ok):
            return False
        manifest = _sb()._read_dict(_sb()._relative(batch, "batch_manifest.json"))
        episodes = manifest.get("targets")
        if (not isinstance(episodes, list) or len(episodes) != count or not isinstance(manifest.get("sentences"), list)
                or any(not isinstance(ep, dict) or ep.get("target_index", i) != i
                       or not isinstance(ep.get("target"), str)
                       or _sb().os.path.normcase(ep["target"]) != _sb().os.path.normcase(Path(targets[i - 1]).name)
                       for i, ep in enumerate(episodes, 1))):
            raise ValueError("批次清单与已提交集的顺序或数量不符")
        return True

    def _job_request(self, data, output):
        resume = data.get("resume_batch_dir")
        if resume:
            batch = self._batch_dir(resume, output)
            with self.batch_lock, _batch_access(batch):
                self._ensure_batch_editable(batch)
                self._flush_stt_batch(batch)
                data = _sb()._read_dict(_sb()._relative(batch, "batch_state.json"))
                if data.get("status") == "completed":
                    raise ValueError("批次已经完成")
                if self._archive_only(batch, data):
                    # The worker reads the original extraction settings from the checkpoint.
                    fields = ("targets", "references", "target_roles", "negative_groups", "export_all_speakers")
                    return {"archive_only": True, "resume_batch_dir": str(batch), "output_root": str(output),
                            "options": {}, **{key: data[key] for key in fields if key in data}}
        targets = [str(_sb().media_path(p)) for p in _sb()._list(data.get("targets"), "targets")]
        if not targets:
            raise ValueError("请至少添加一个待提取文件")
        prefs = _sb().load_settings()
        excluded = {"blind_mode", "auto_next_on_rate", "auto_jump_on_create", "check_updates_on_startup",
                    "export_fade_ms", "export_pad_ms", "llm_base_url", "llm_model", "llm_api_key",
                    "asr_api_base_url", "asr_api_model", "asr_api_key"}
        # Older checkpoints always used HP2, even if today's preferences select another model.
        options = {key: default if resume and key.startswith("vocal_separator_") else prefs[key]
                   for key, default in DEFAULT_SETTINGS.items() if key not in excluded}
        options["cluster_identity_mode"] = "enforce"
        extra = {"cluster_bootstrap", "cluster_bootstrap_max_rounds", "cluster_target_margin",
                 "cluster_keep_narration", "cluster_embedding_cache", "cluster_require_dominant",
                 "cluster_wavlm_channel", "cluster_wespeaker_arbitration", "cluster_raw_crosscheck",
                 "cluster_cross_episode_pool", "silence_split_seconds", "normalize_lufs", "target_lufs"}
        supplied = _sb()._object(data.get("options", {}), "options")
        options.update((key, value) for key, value in supplied.items() if key in options or key in extra)
        options["stt_language"] = normalize_stt_language(options["stt_language"])
        self._select_asr_options(options, supplied, prefs)
        if options["asr_model"] != "custom" or options["asr_engine"] == "openai_api":
            options["asr_model_path"] = ""
        validate_vocal_separator(options["vocal_separator_model"], options["vocal_separator_overlap"])
        for key in ("vocal_separator_path", "vocal_separator_config_path"):
            if options["vocal_separator_model"] != "custom":
                options[key] = ""
            elif not isinstance(options[key], str) or _contains_api_key(options[key], _api_secrets(prefs)):
                raise ValueError("人声分离模型及配置路径必须为字符串，且不能包含 API Key")
            else:
                options[key] = options[key].strip()
        for key in ("use_diarization", "use_target_extract", "use_stt"):
            options[key] = bool(options.get(key, True))
        options["use_target_extract"] = options["use_diarization"] and options["use_target_extract"]
        roles, groups = [], []
        if options["use_target_extract"]:
            raw_roles = data.get("target_roles") or [{"references": data.get("references") or []}]
            for i, role in enumerate(_sb()._list(raw_roles, "target_roles"), 1):
                refs = [str(_sb().media_path(p)) for p in _sb()._list(_sb()._object(role, "role").get("references", []), "references")]
                if refs:
                    roles.append({"name": str(role.get("name") or f"角色 {i}"), "references": refs})
            groups = [[str(_sb().media_path(p)) for p in _sb()._list(g, "排除参考")] for g in _sb()._list(data.get("negative_groups", []), "negative_groups") if g]
        subtitles = {}
        for target, name in _sb()._object(data.get("subtitles", {}), "subtitles").items():
            path = _sb()._path(name).resolve(strict=True)
            if path.suffix.lower() not in SUBTITLE_SUFFIXES or not path.is_file():
                raise ValueError(f"无效字幕：{name}")
            subtitles[str(_sb().media_path(target))] = str(path)
        tracks = {str(_sb().media_path(k)): int(v) for k, v in _sb()._object(data.get("audio_tracks", {}), "audio_tracks").items()}
        sub_tracks = {str(_sb().media_path(k)): int(v) for k, v in _sb()._object(data.get("subtitle_tracks", {}), "subtitle_tracks").items()}
        disabled_subs = sorted({str(_sb().media_path(p)) for p in _sb()._list(data.get("disabled_subtitles", []), "disabled_subtitles") if p})
        target_set = set(targets)
        if (set(subtitles) | set(tracks)) - target_set or any(v < 0 for v in tracks.values()):
            raise ValueError("字幕或音轨绑定无效")
        if (set(sub_tracks) | set(disabled_subs)) - target_set or any(v < 0 for v in sub_tracks.values()):
            raise ValueError("字幕轨或禁用字幕绑定无效")
        for target in disabled_subs:
            subtitles.pop(target, None)
            sub_tracks.pop(target, None)
        for target in subtitles:
            sub_tracks.pop(target, None)
        if not 0.50 <= float(options["speaker_threshold"]) <= 0.90:
            raise ValueError("声纹阈值应在 0.50 到 0.90 之间")
        if options.get("cluster_bootstrap") and options.get("export_all_sentences"):
            raise ValueError("单集自适应扩充参考与输出全部单句不能同时开启")
        request = {"targets": targets, "target_roles": roles, "references": roles[0]["references"] if roles else [],
                   "subtitles": subtitles, "subtitle_tracks": sub_tracks, "disabled_subtitles": disabled_subs,
                   "audio_tracks": tracks, "negative_groups": groups,
                   "export_all_speakers": options["use_diarization"] and bool(data.get("export_all_speakers") or not roles),
                   "options": options, "output_root": str(output)}
        if options["use_stt"] and options["asr_engine"] == "openai_api":
            request["asr_api_config"] = self._asr_public_config(prefs)
        if options.get("use_llm_correction"):
            if prefs["llm_base_url"]:
                normalize_chat_completions_url(prefs["llm_base_url"])
            request["llm_config"] = {"base_url": prefs["llm_base_url"], "model": prefs["llm_model"]}
        if resume:
            request["resume_batch_dir"] = str(batch)
        return request

    def _check_runtime_and_components(self, required_component_keys: Sequence[str], *,
                                      suggested_install_keys: Sequence[str] | None = None,
                                      reason: str = "", requires_python: bool = True,
                                      python_only: bool = False) -> dict | None:
        layout = InstallLayout(self.install_root)
        ctx = self.context
        ready_assets = {}
        if not python_only:
            ready_assets, _ = _sb().scan_assets(layout, None, quick=not requires_python)
            if ctx:
                with self.lock:
                    ctx.assets = ready_assets
        runtime_mb = 0
        if requires_python:
            python = ctx.python if ctx and ctx.python and ctx.python.is_file() else None
            if python_only:
                python = _sb().discover_any_python(python, install_root=self.install_root)
            elif python is None:
                python = _sb().discover_python(None, install_root=self.install_root)
            if python is None or (not python_only and self._verified_python != python):
                paths = [layout.packages, (ctx.source_root if ctx else layout.resource) / "vendor"]
                modules = _sb().probe_modules(python, paths) if python else {}
                if not (modules.get("torch") and modules.get("torchaudio")):
                    runtime_mb = PYTHON_PORTABLE_TORCH_MB if getattr(sys, "frozen", False) else PYTHON_DOWNLOAD_MB
                elif not all(modules.get(name) for name in MODULE_PACKAGES):
                    runtime_mb = 120
                self._verified_python = None if runtime_mb else python
            if ctx and python:
                ctx.python = python
        if not runtime_mb and all(k in ready_assets for k in required_component_keys):
            return None
        requested = set(suggested_install_keys or required_component_keys)
        missing_specs = [s for s in COMPONENTS if s.key in requested and s.key not in ready_assets]
        missing_keys = [s.key for s in missing_specs]
        groups = [g for g in FEATURE_GROUPS if requested.issuperset(g.component_keys)]
        if not groups:
            groups = [g for g in FEATURE_GROUPS if requested.intersection(g.component_keys) - {"vad_model"}]
        missing_groups = [g.label for g in groups if any(k in missing_keys for k in g.component_keys)]
        if any(set(model["own_component_keys"]).intersection(missing_keys) for model in ASR_MODELS):
            label = next(group.label for group in FEATURE_GROUPS if group.key == "stt")
            if label not in missing_groups:
                missing_groups.append(label)
        vocal_models = [model["id"] for model in VOCAL_SEPARATOR_MODELS
                        if model["removable"] and model["component_key"] in missing_keys]
        if vocal_models:
            missing_groups.append("人声分离模型")
        install_keys = missing_keys or list(dict.fromkeys(required_component_keys))
        if runtime_mb and not missing_keys and python_free_selection(tuple(install_keys)):
            install_keys = []
        return {"started": False, "needs_install": True, "missing_runtime": bool(runtime_mb),
                "runtime_download_mb": runtime_mb, "missing_groups": missing_groups,
                "missing_components": [{"key": s.key, "label": s.label, "download_mb": s.estimate_mb}
                                       for s in missing_specs],
                "component_keys": install_keys,
                **({"vocal_separator_models": vocal_models} if vocal_models else {}),
                "total_download_mb": runtime_mb + sum(s.estimate_mb for s in missing_specs), "reason": reason}

    def _asr_components(self, options, settings=None):
        model_id = options.get("asr_model", "whisper_turbo")
        if not model_id:
            raise ValueError("请先选择已安装的 ASR 模型或配置自定义识别引擎")
        if model_id == "custom":
            engine = options.get("asr_engine", "auto")
            if engine == "openai_api":
                self._asr_api_settings(settings or _sb().load_settings())
            else:
                try:
                    path = options.get("asr_model_path")
                    if engine == "auto" and path:
                        engine = detect_local_asr_engine(path)
                        options["asr_engine"] = engine
                    if engine == "whisper_vulkan":
                        self._vulkan_paths(options)
                    else:
                        _sb().resolve_asr_model(engine, model_id, path)
                except OSError as exc:
                    raise ValueError(str(exc)) from exc
            return []
        if model_id not in ASR_BY_ID:
            raise ValueError("未知 ASR 模型")
        return list(ASR_BY_ID[model_id]["own_component_keys"])

    def _job_components(self, request):
        if request.get("archive_only"):
            return [], ()
        options = request["options"]
        required = []
        if (options["use_diarization"] or not options["use_stt"]
                or options.get("asr_model") not in ("custom", "whisper_turbo_vulkan")):
            required.append("vad_model")
        if options["use_stt"]:
            required.extend(self._asr_components(options))
        if options["use_diarization"] or not options["use_stt"]:
            model = options.get("vocal_separator_model", "uvr_hp2")
            overlap = options.get("vocal_separator_overlap", 2)
            validate_vocal_separator(model, overlap)
            if model == "custom":
                _sb().resolve_vocal_separator(model, options.get("vocal_separator_path", ""),
                                              options.get("vocal_separator_config_path", ""), overlap)
            else:
                required.extend(VOCAL_SEPARATOR_BY_ID[model]["component_keys"])
            if options.get("use_singing_detector", True):
                required.append("panns_model")
            if options.get("use_overlap_detector", True):
                required.append("overlap_model")
        if options["use_diarization"]:
            required.extend(("sv_model", "camplus_model", "anime_char_model", "anime_va_model"))
            if options["use_target_extract"] and request["target_roles"]:
                required.extend(("wavlm_model", "wespeaker_model", "classifier_v2"))
        return required, tuple(required)

    def _release_extraction(self):
        self._process = self._process_job = None
        self._activity = self._active_extraction_batch = None
        self._stt_ready.notify_all()

    def start_job(self, data):
        with self.lock:
            self._claim("extraction")
            ctx = self.context
        try:
            output = _sb()._path(data.get("output_root") or self.output_root).resolve()
            # Keep resume validation and reservation atomic with STT manifest writes.
            with self.batch_lock:
                request = self._job_request(data, output)
                if request.get('resume_batch_dir'):
                    batch = Path(request['resume_batch_dir']).resolve()
                    if self._has_pending_stt(batch, include_external=True):
                        raise _sb().BusyError("该批次仍有语音识别任务正在进行，请等待识别完成后再继续未完成批次")
                else:
                    request['reserved_batch_id'] = new_batch_id()
                    batch = output / request['reserved_batch_id']
                with self.lock:
                    self._active_extraction_batch = batch.resolve()
            required, suggested = self._job_components(request)
            archive_only = request.pop("archive_only", False)
            reason = "补写 ZIP 需要先安装 Python 运行环境" if archive_only else "本次提取需要先安装缺失的运行环境或模型"
            check = self._check_runtime_and_components(required, suggested_install_keys=suggested,
                                                      python_only=archive_only, reason=reason)
            if check is not None:
                if not archive_only and check.get("missing_runtime") and not check.get("missing_components"):
                    options = request["options"]
                    reason = "运行完整音视频提取流水线仍需先安装 Python / PyTorch 运行环境"
                    if options.get("use_stt") and options.get("asr_engine") == "whisper_vulkan":
                        reason = "Vulkan 引擎已就绪（可用于审听台词识别），但" + reason
                    check["reason"] = reason
                with self._stt_ready:
                    self._release_extraction()
                return check
            if not ctx:
                raise ValueError("请先完成安装或环境扫描")
        except Exception:
            with self._stt_ready:
                self._release_extraction()
            raise
        with self.lock:
            process = job = request_path = log = feedback = None
            try:
                if self.shutdown_requested.is_set():
                    raise _sb().BusyError("工作室已关闭")
                stored = {} if archive_only else _sb().load_settings()
                if _job_has_credentials(request, _api_secrets(stored)):
                    raise ValueError("任务参数不能包含 API Key")
                self._stop_stt_worker()
                env = ctx.backend_environment(output)
                env.pop("VOICE_EXTRACT_ASR_API_KEY", None)
                env.pop("VOICE_EXTRACT_LLM_API_KEY", None)
                if not archive_only:
                    if request.get("asr_api_config"):
                        if self._asr_public_config(stored) != request["asr_api_config"]:
                            raise ValueError("ASR 接口配置已变更，请重新启动提取")
                        env["VOICE_EXTRACT_ASR_API_KEY"] = self._asr_api_settings(stored)["api_key"]
                    if request.get("llm_config"):
                        if stored["llm_base_url"] != request["llm_config"]["base_url"]:
                            raise ValueError("LLM 接口配置已变更，请重新启动提取")
                        env["VOICE_EXTRACT_LLM_API_KEY"] = (stored["llm_api_key"]
                                                            or _sb().os.getenv("VOICE_EXTRACT_LLM_API_KEY", ""))
                feedback = _sb().BatchFeedback(ctx.layout.logs, batch, request)
                request['report_runtime'] = True
                output.mkdir(parents=True, exist_ok=True)
                ctx.layout.requests.mkdir(parents=True, exist_ok=True)
                ctx.layout.logs.mkdir(parents=True, exist_ok=True)
                job_id = uuid.uuid4().hex
                request_path = ctx.layout.requests / f"request_{job_id}.json"
                _sb()._atomic_json(request_path, request)
                log = (ctx.layout.logs / f"job_{job_id}.log").open("w", encoding="utf-8", buffering=1)
                if not request["options"].get("cleanup_work", False):
                    env.setdefault("VOICE_EXTRACT_PERSIST_CACHE", "1")
                process = subprocess.Popen(
                    [str(ctx.python), "-u", str(ctx.source_root / "desktop_worker.py"), str(request_path)],
                    cwd=ctx.source_root, env=env, stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                    creationflags=_sb()._NO_WINDOW | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                )
                job = _sb()._WorkerJob(process)
                self._process, self._process_job, self._cancelled = process, job, False
                self.output_root = output
                self._logs.clear()
                self._job_rejected_count = 0
                self._job_completed_episodes = []
                self._job = {"running": True, "status": "running", "progress": 0, "message": "提取任务已启动",
                             "rows": [], "id": job_id, "log_path": log.name, "started_at": time.time()}
                self._reader = threading.Thread(target=self._read_worker, args=(process, job, request_path, log, feedback),
                                                name="studio-extraction")
                self._reader.start()
                return {"started": True, "id": job_id}
            except Exception as exc:
                self._release_extraction()
                self._job.update(running=False, status="idle")
                if feedback is not None:
                    feedback.finish('failed', f'{type(exc).__name__}: {exc}')
                if job:
                    job.close()
                if process:
                    process.kill()
                    process.wait()
                    process.stdout.close()
                if log:
                    log.close()
                if request_path:
                    request_path.unlink(missing_ok=True)
                raise

    def _read_worker(self, process, job, request_path, log, feedback):
        terminal = None
        try:
            with log, process.stdout as stream:
                for raw in stream:
                    log.write(raw)
                    line = raw.rstrip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        event = None
                    kind = event.get("type") if isinstance(event, dict) else None
                    if kind == 'feedback_runtime':
                        feedback.runtime(event)
                        continue
                    if kind == 'progress':
                        feedback.progress(event.get('value', 0), event.get('message', ''))
                    elif kind == 'episode_complete':
                        feedback.episode(event)
                    elif kind is None:
                        feedback.worker_line(line)
                    with self.lock:
                        if kind == "progress":
                            self._job.update(progress=event.get("value", 0), message=event.get("message", ""))
                            self._logs.append(self._job["message"])
                            self.events.publish("job_progress", event)
                        elif kind == "episode_complete":
                            episode_index = event.get("episode_index")
                            if isinstance(episode_index, str) and episode_index.isdecimal():
                                episode_index = int(episode_index)
                            if type(episode_index) is int and episode_index not in self._job_completed_episodes:
                                self._job_completed_episodes.append(episode_index)
                            self._job["rows"].extend(event.get("rows") or [])
                            self._job_rejected_count += event.get("rejected_count", 0)
                            self.events.publish("job_episode", event)
                        elif kind in ("complete", "error"):
                            if kind == "complete":
                                self._job_rejected_count = event.get("rejected_count", self._job_rejected_count)
                            terminal = event
                        else:
                            self._logs.append(line)
                            self.events.publish("job_log", {"message": line})
        except Exception as exc:
            terminal = {"type": "error", "message": str(exc)}
            if process.poll() is None:
                process.kill()
        finally:
            code = process.wait()
            if self._cancelled:
                terminal = {"type": "error", "message": "任务已取消", "cancelled": True}
            elif terminal is None or (code and terminal.get("type") == "complete"):
                terminal = {"type": "error", "message": f"提取进程未正常完成（退出码 {code}）"}
            success = terminal['type'] == 'complete'
            status = 'completed' if success else ('cancelled' if self._cancelled else 'failed')
            feedback.finish(status, terminal.get('traceback') or terminal.get('message', ''), code)
            try:
                request_path.unlink(missing_ok=True)
            finally:
                with self.lock:
                    job.close()
                    if success:
                        self._job.update(progress=1, rows=terminal.get("rows") or [])
                    self._job.update(running=False, status="idle", message=terminal.get("message", "提取完成"),
                                     result=terminal)
                    self._logs.append(self._job["message"])
                    self._release_extraction()
                    self.events.publish("job_complete" if success else "job_error", terminal)

    def cancel_job(self):
        with self.lock:
            process = self._process
            if process is None or process.poll() is not None:
                return {"cancelled": False}
            self._cancelled = True
            self._job.update(message="正在停止任务")
            try:
                process.terminate()
            finally:
                self._process_job.close()
            return {"cancelled": True}

    def clear_work(self):
        with self.lock:
            self._claim("clear-work")
        try:
            root = self.install_root.resolve()
            work = _sb()._relative(root, "work")
            if self.output_root.resolve().is_relative_to(work) or work.is_relative_to(self.output_root.resolve()):
                raise ValueError("工作目录与输出目录重叠")
            removed = 0
            if work.is_dir():
                for path in work.iterdir():
                    if _sb()._linked(path):
                        continue
                    if path.is_dir() and re.fullmatch(
                        r"\d{8}_\d{6}_(?:batch_[0-9a-f]{6}_(?:\d{3,}|shared_refs)|[0-9a-f]{6})", path.name
                    ):
                        shutil.rmtree(path)
                    elif path.is_file() and re.fullmatch(r"python-\d+\.\d+\.\d+-amd64\.exe(?:\.part)?", path.name):
                        path.unlink()
                    else:
                        continue
                    removed += 1
            requests = _sb()._relative(work, "desktop_requests")
            requests.mkdir(parents=True, exist_ok=True)
            for path in requests.iterdir():
                if not _sb()._linked(path) and path.is_file() and re.fullmatch(r"request_[0-9a-f]{32}\.json", path.name):
                    path.unlink()
                    removed += 1
            return {"removed": removed, "path": str(work)}
        finally:
            with self.lock:
                self._activity = None

    def _discard_update_plans(self, root):
        for repair in (False, True):
            self._plans.pop((root, repair), None)

    def check_updates(self, *, allow_repair: bool = False):
        allow_repair = bool(allow_repair)
        manifest = _sb().fetch_remote_manifest()
        with self.lock:
            if self._checking_updates or self._activity in ("update", "runtime_switch", "install"):
                raise _sb().BusyError("正在检查更新、安装或切换运行库，请稍后再试")
            root = self.install_root
            self._checking_updates = True
        try:
            plan = _sb().compute_update_plan(root, manifest, allow_repair=allow_repair)
            with self.lock:
                self._plans[root, allow_repair] = plan
        finally:
            with self.lock:
                self._checking_updates = False
        repair_verified = allow_repair and int(plan.remote_build or 0) >= int(plan.current_build or 0)
        return {"repair_mode": allow_repair, "repair_verified": repair_verified,
                "repair_skip_reason": "远端清单版本低于本地，未执行完整性校验" if allow_repair and not repair_verified else "",
                "has_update": plan.has_update, "is_newer_version": plan.is_newer_version,
                "has_code_update": plan.has_code_update, "runtime_compat": plan.runtime_compat,
                "runtime_migration": asdict(plan.runtime_migration) if plan.runtime_migration else None,
                "runtime_download_bytes": plan.runtime_download_bytes,
                "runtime_download_size": format_bytes(plan.runtime_download_bytes),
                "current_version": plan.current_version, "current_build": plan.current_build,
                "remote_version": plan.remote_version, "remote_build": plan.remote_build,
                "changelog": plan.changelog, "published_at": plan.published_at,
                "download_bytes": plan.download_bytes, "download_size": format_bytes(plan.download_bytes),
                "changed_files": [asdict(f) for f in plan.changed_files], "removed_files": plan.removed_files,
                "exe_update": asdict(plan.exe_update) if plan.exe_update else None}

    def _require_runtime_idle(self):
        if self._process is not None or self._corpus_activity or self._activity in ("extraction", "export_seeds"):
            raise _sb().BusyError("当前有正在运行的提取或导出任务，请先等待完成或取消后再切换运行环境")

    def _pause_runtime_worker(self):
        with self._stt_ready:
            self._runtime_switching = True
            self._stop_stt_worker()

    def _refresh_runtime(self, root):
        with self.lock:
            self._verified_python = None
            self._discard_update_plans(root)
            self.inspection = {}
            previous = self.context
        python = InstallLayout(root).python
        context = _sb().load_cached_context(root) or previous
        scan = _sb().quick_component_snapshot(root, python)
        compat = scan.get("runtime_compat") or self._inspect_runtime(root)
        scan["runtime_compat"] = compat
        scan["python"] = str(python)
        scan["runtime"] = {key: compat.get(key, "") for key in ("python_version", "torch_version", "cuda_build")}
        scan["runtime"]["version"] = compat.get("python_version", "")
        with self.lock:
            if context is not None:
                context.python = python
            self.context, self.inspection = context, scan

    def apply_updates(self, data):
        data = data or {}
        allow_repair = bool(data.get("allow_repair", False))
        apply_runtime_migration = bool(data.get("apply_runtime_migration", False))

        def run(report):
            with self.lock:
                root = self.install_root
                plan = self._plans.pop((root, allow_repair), None)
            if plan is None or plan.current_build != _sb().local_version_info(root)["build"]:
                plan = _sb().compute_update_plan(root, _sb().fetch_remote_manifest(), allow_repair=allow_repair)
            migrate = apply_runtime_migration and plan.runtime_migration is not None
            if not plan.has_code_update and not migrate:
                return {"updated_files": 0, "version": plan.current_version}
            if migrate:
                if plan.runtime_migration.driver_warning:
                    raise RuntimeError(plan.runtime_migration.driver_warning)
                self._pause_runtime_worker()
            with self.lock:
                self._discard_update_plans(root)
            result = _sb().apply_update_plan(root, plan, reporter=report, apply_runtime_migration=apply_runtime_migration)
            if result.get("runtime_migrated"):
                self._refresh_runtime(root)
            if data.get("relaunch"):
                _sb().relaunch_application(root)
                self.shutdown_requested.set()
            return result
        with self.lock:
            if apply_runtime_migration:
                self._require_runtime_idle()
            return self._background_task("update", "update_progress", run)

    def switch_runtime(self, data):
        target = self._runtime_profile(data.get("target_profile")) or "auto"

        def run(report):
            from launcher.desktop_bootstrap import stage_and_switch_runtime

            with self.lock:
                root = self.install_root
                plan = self._plans.get((root, False)) or self._plans.get((root, True))
            compat = _sb().inspect_installed_runtime(root)
            resolved = compat["recommended_profile"] if target == "auto" else target
            warning = compat.get("driver_warning") if resolved == compat["recommended_profile"] else ""
            warning = warning or runtime_driver_warning(resolved, compat.get("nvidia") or {})
            if warning:
                raise RuntimeError(warning)
            archive = _sb().runtime_archive_for(plan.manifest, resolved) if plan else {}
            archive_meta = archive if archive.get("url") and archive.get("sha256") else None
            self._pause_runtime_worker()
            result = stage_and_switch_runtime(root, resolved, report, archive_meta=archive_meta)
            self._refresh_runtime(root)
            _sb().save_update_state(root, {**_sb().load_update_state(root), "runtime_profile": resolved})
            if data.get("relaunch"):
                _sb().relaunch_application(root)
                self.shutdown_requested.set()
            return {**result, "runtime_migrated": True, "runtime_profile": resolved,
                    "runtime_method": result.get("method", "")}
        with self.lock:
            self._require_runtime_idle()
            return self._background_task("runtime_switch", "runtime_progress", run)

    def close(self):
        self.shutdown()

    def shutdown(self):
        self.shutdown_requested.set()
        try:
            self._shutdown()
        finally:
            with self.batch_lock:
                self._schedule_stt_heartbeat()
                self._release_stt_owner()

    def _shutdown(self):
        corpus_worker.terminate_active_workers()
        with self.batch_lock:
            self._batch_ready.notify_all()
            self._cancel_stt_queue()
            if self._stt_thread is not None and self._stt_thread.is_alive():
                self._stt_queue.put(None)
        with self._stt_ready:
            self._stop_stt_worker()
            self._stt_ready.notify_all()
        self.cancel_job()
        with self.batch_lock:
            if self._batch_changes is not None:
                self._batch_changes.close()
            try:
                self._flush_all_stt_batches()
            except OSError:
                logging.getLogger(__name__).exception("保存转写结果失败，等待后台任务退出后重试")
        with self.lock:
            threads = {self._reader, self._background, self._corpus_thread, self._stt_thread}
        for thread in threads:
            if thread and thread.is_alive() and thread != threading.current_thread():
                thread.join()
        with self.batch_lock:
            # The consumer may have seen shutdown just before the wake-up sentinel was posted.
            self._cancel_stt_queue()
            self._flush_all_stt_batches()
