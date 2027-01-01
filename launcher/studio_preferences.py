"""Studio settings, credentials, theme presets and background images."""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path, PureWindowsPath
import re
import tempfile
from urllib.parse import unquote

from extractor.asr_backend import ASR_ENGINES, normalize_audio_transcriptions_url, validate_asr_api_config
from extractor.vocal_separator import validate_vocal_separator
from extractor.languages import normalize_stt_language
from extractor.llm_correction import normalize_chat_completions_url
from launcher.desktop_bootstrap import ASR_BY_ID, ASR_MODELS
from launcher.desktop_settings import DEFAULT_SETTINGS, public_settings, sanitize_settings
from launcher.studio_batches import _sb


IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
_MAX_IMAGE_BYTES = 25 * 1024 * 1024
_MAX_PRESET_BYTES = 36 * 1024 * 1024
_IMAGE_MIMES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".webp": "image/webp", ".bmp": "image/bmp"}
_STUDIO_SETTINGS = "voice_extractor_studio_settings.json"
HEX_COLOR = re.compile(r"#[0-9A-Fa-f]{6}")
_APPEARANCE_RANGES = (("panel_opacity", 0.45, 0.96, 0.78), ("bg_blur", 0, 24, 2),
                      ("bg_opacity", 0.05, 1.00, 0.85), ("bg_brightness", 0.20, 1.00, 0.72))


def themes_dir() -> Path:
    return _sb().settings_path().parent / "themes"


def _check_image_header(ext: str, header: bytes):
    if ext == ".webp":
        valid = header.startswith(b"RIFF") and header[8:12] == b"WEBP"
    else:
        signature = {".png": b"\x89PNG\r\n\x1a\n", ".jpg": b"\xff\xd8\xff",
                     ".jpeg": b"\xff\xd8\xff", ".bmp": b"BM"}.get(ext)
        valid = signature is not None and header.startswith(signature)
    if not valid:
        raise ValueError("背景图片内容与图片格式不符")


def _decode_image_data_uri(data_uri: str) -> tuple[str, bytes]:
    if not isinstance(data_uri, str):
        raise ValueError("背景图片须为 data URI")
    match = re.match(r"data:image/(png|jpeg|jpg|webp|bmp);base64,", data_uri)
    if not match:
        raise ValueError("背景图片 data URI 格式无效")
    if len(data_uri) - match.end() > 4 * ((_MAX_IMAGE_BYTES + 2) // 3):
        raise ValueError("背景图片不能超过 25 MiB")
    content = base64.b64decode(data_uri[match.end():], validate=True)
    if not 0 < len(content) <= _MAX_IMAGE_BYTES:
        raise ValueError("背景图片为空或超过 25 MiB")
    ext = ".jpg" if match[1] == "jpeg" else "." + match[1]
    _check_image_header(ext, content[:12])
    return ext, content


def _image_file(path: Path, *, header_only=False) -> bytes:
    path = _sb()._plain_path(path)
    if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
        raise ValueError("请选择支持的图片文件")
    with path.open("rb") as stream:
        if not 0 < _sb().os.fstat(stream.fileno()).st_size <= _MAX_IMAGE_BYTES:
            raise ValueError("背景图片为空或超过 25 MiB")
        content = stream.read(12 if header_only else _MAX_IMAGE_BYTES + 1)
    if len(content) > _MAX_IMAGE_BYTES:
        raise ValueError("背景图片不能超过 25 MiB")
    _check_image_header(path.suffix.lower(), content[:12])
    return content


def _encode_image_data_uri(path: Path) -> str:
    encoded = base64.b64encode(_image_file(path)).decode("ascii")
    return f"data:{_IMAGE_MIMES[path.suffix.lower()]};base64,{encoded}"


def _atomic_image(path: Path, content: bytes):
    descriptor, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with _sb().os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
        _sb().os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _preset_path(filename: str) -> Path:
    if (not isinstance(filename, str) or filename != filename.strip() or PureWindowsPath(filename).name != filename
            or Path(filename).suffix.lower() != ".json"):
        raise ValueError("请选择预设目录中的 JSON 文件")
    return _sb()._relative(_sb()._plain_path(themes_dir()).resolve(), filename)


def _read_preset(path: Path) -> dict:
    with path.open("rb") as stream:
        if _sb().os.fstat(stream.fileno()).st_size > _MAX_PRESET_BYTES:
            raise ValueError("预设文件不能超过 36 MiB")
        content = stream.read(_MAX_PRESET_BYTES + 1)
    if len(content) > _MAX_PRESET_BYTES:
        raise ValueError("预设文件不能超过 36 MiB")
    raw = json.loads(content.decode("utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("外观预设必须是 JSON 对象")
    return raw


def _preset_image_path(root: Path, value) -> Path | None:
    if not value:
        return None
    if not isinstance(value, str) or value != value.strip() or PureWindowsPath(value).suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError("预设背景图片路径无效")
    return _sb()._relative(_sb()._plain_path(root).resolve(), value)


def _preset_metadata(path: Path, raw: dict, *, valid_inline=False) -> dict:
    cleaned = _clean_theme_preset(raw)
    relative = ""
    try:
        image = _preset_image_path(path.parent, raw.get("bg_image"))
        if image:
            _image_file(image, header_only=True)
            relative = image.relative_to(path.parent).as_posix()
    except (OSError, ValueError):
        pass
    has_image = bool(relative) or valid_inline
    if not has_image and raw.get("bg_image_data"):
        try:
            _decode_image_data_uri(raw["bg_image_data"])
            has_image = True
        except ValueError:
            pass
    return {**cleaned, "file": path.name, "bg_image": relative, "has_bg_image": has_image,
            "bg_enabled": bool(raw.get("bg_enabled", has_image))}


def _remove_unused_assets(root: Path, candidates: set[Path]):
    assets = root / "assets"
    candidates = {p for p in candidates if assets in p.parents and not _sb()._linked(p) and p.is_file()}
    if not candidates:
        return
    for preset in root.glob("*.json"):
        if _sb()._linked(preset) or not preset.is_file():
            continue
        try:
            referenced = _preset_image_path(root, _read_preset(preset).get("bg_image"))
        except (ValueError, RecursionError):
            continue
        except OSError:
            return
        candidates.discard(referenced)
        if not candidates:
            return
    for path in candidates:
        path.unlink(missing_ok=True)


def _relative_luminance(hex_color: str) -> float:
    channels = (channel / 255 for channel in bytes.fromhex(hex_color[1:]))
    red, green, blue = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _is_light_hex(hex_color: str) -> bool:
    return _relative_luminance(hex_color) >= 0.42


def _clean_theme_preset(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("外观预设必须是 JSON 对象")
    name = raw.get("name")
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 64:
        raise ValueError("外观预设名称须为 1 至 64 个字符")
    if "theme" in raw and raw["theme"] not in ("dark", "light"):
        raise ValueError("theme 须为 dark 或 light")
    cleaned = {"name": name.strip()}
    for key in ("accent_color", "wave_color", "backdrop_color"):
        value = raw.get(key)
        if not isinstance(value, str) or not HEX_COLOR.fullmatch(value):
            raise ValueError(f"{key} 须为 #RRGGBB 颜色")
        cleaned[key] = value
    for key in ("panel_color", "text_color"):
        value = raw.get(key, "")
        if value != "" and (not isinstance(value, str) or not HEX_COLOR.fullmatch(value)):
            raise ValueError(f"{key} 须为空或 #RRGGBB 颜色")
        cleaned[key] = value
    effective_color = cleaned["panel_color"] or cleaned["backdrop_color"]
    cleaned["theme"] = raw.get("theme", "light" if _is_light_hex(effective_color) else "dark")
    for key, low, high, _ in _APPEARANCE_RANGES:
        value = raw.get(key)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"{key} 须在 {low} 至 {high} 之间")
        cleaned[key] = value
    return cleaned


def _stored_background(root, name):
    if not isinstance(name, str) or not name:
        return None
    if name != name.strip() or PureWindowsPath(name).name != name or Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError("背景图片必须是设置目录内的图片文件名")
    path = _sb()._relative(root.resolve(), name)
    return path if path.is_file() else None


def _appearance(values, root, *, strict=False):
    def checked(key, default, valid):
        value = values.get(key, default)
        if valid(value):
            return value
        if strict:
            raise ValueError(f"{key} 的值无效")
        return default

    result = {
        "theme": checked("theme", "dark", lambda v: v in ("light", "dark")),
        "merge_audio_mode": checked("merge_audio_mode", "timeline", lambda v: v in ("timeline", "concat")),
        "accent_preset": checked("accent_preset", "", lambda v: isinstance(v, str) and (len(v) <= 64 or
                                 (len(v) <= 255 and PureWindowsPath(v).name == v and v.lower().endswith(".json")))),
    }
    for key, default in (("accent_color", "#E5A54B"), ("wave_color", "#8BA3C7")):
        result[key] = checked(key, default, lambda v: isinstance(v, str) and HEX_COLOR.fullmatch(v))
    for key in ("surface_tint", "panel_color", "text_color"):
        result[key] = checked(key, "", lambda v: isinstance(v, str) and (v == "" or HEX_COLOR.fullmatch(v)))
    result["backdrop_color"] = checked("backdrop_color", result["surface_tint"] or "#111317",
                                       lambda v: isinstance(v, str) and HEX_COLOR.fullmatch(v))
    for key, low, high, default in _APPEARANCE_RANGES:
        value = checked(key, default, lambda v: type(v) in (int, float) and
                        (isinstance(v, int) or math.isfinite(v)))
        result[key] = float(max(low, min(high, value)))
    name = checked("bg_image", "", lambda v: isinstance(v, str))
    try:
        image = _stored_background(root, name)
    except (ValueError, OSError):
        if strict:
            raise
        image = None
    result["bg_image"] = name if image else ""
    result["bg_enabled"] = checked("bg_enabled", bool(image), lambda v: isinstance(v, bool)) and bool(image)
    return result, image


def _remove_background_files(root, keep=None):
    for path in root.glob("custom_background.*"):
        if path != keep and (path.is_symlink() or path.is_file()):
            path.unlink(missing_ok=True)


def _same_api_url(left, right, normalize):
    left = str(left or "").strip()
    right = str(right or "").strip()
    if left == right:
        return True
    if not left or not right:
        return False
    try:
        return normalize(left) == normalize(right)
    except ValueError:
        return False


def _api_secrets(settings):
    # Local API servers often use short placeholders such as "0" and "test".
    return {key for key in (settings.get("asr_api_key"), settings.get("llm_api_key"),
                            _sb().os.getenv("VOICE_EXTRACT_ASR_API_KEY"), _sb().os.getenv("VOICE_EXTRACT_LLM_API_KEY"))
            if key and len(key) >= 8}


def _contains_api_key(value, secrets):
    return any(key in value or key in unquote(value) for key in secrets)


def _job_has_credentials(value, secrets):
    if isinstance(value, dict):
        for key, item in value.items():
            name = str(key).strip().lower().replace("-", "_")
            if (name.endswith(("api_key", "apikey"))
                    or name in {"authorization", "proxy_authorization", "secret", "client_secret", "password",
                                "token", "access_token"}):
                return True
            if name in {"asr_api_config", "llm_config"}:
                if (not isinstance(item, dict) or item.keys() != {"base_url", "model"}
                        or any(not isinstance(v, str) or _contains_api_key(v, secrets) for v in item.values())):
                    return True
            elif _job_has_credentials(item, secrets):
                return True
    elif isinstance(value, (list, tuple)):
        return any(_job_has_credentials(item, secrets) for item in value)
    return isinstance(value, str) and value in secrets


class StudioPreferencesMixin:
    def _read_appearance(self):
        path = _sb().settings_path().with_name(_STUDIO_SETTINGS)
        try:
            stored = _sb()._read_dict(path)
        except (OSError, ValueError):
            stored = {}
        return _appearance(stored, path.parent)

    def get_settings(self):
        with self.lock:
            appearance, image = self._read_appearance()
            st = image.stat() if image else None
            return {**public_settings(_sb().load_settings()), **appearance, "has_bg_image": image is not None,
                    "bg_version": f"{st.st_mtime_ns}-{st.st_size}-{self._bg_seq}" if st else self._bg_seq}

    @staticmethod
    def _select_asr_options(options, changes, stored):
        engine = options["asr_engine"]
        if engine not in ASR_ENGINES:
            raise ValueError("未知 ASR 引擎")
        model = options["asr_model"]
        if not isinstance(model, str) or (model not in ASR_BY_ID and model not in ("custom", "")):
            raise ValueError("未知 ASR 模型")
        if "asr_model" not in changes and model != "custom" and engine != stored["asr_engine"]:
            model = next((item["id"] for item in ASR_MODELS if item["engine"] == engine), "custom")
            options["asr_model"] = model
        if model in ASR_BY_ID:
            options["asr_engine"] = ASR_BY_ID[model]["engine"]

    def set_settings(self, changes):
        cancel_before = None
        with self.lock:
            path = _sb().settings_path().with_name(_STUDIO_SETTINGS)
            current, _ = self._read_appearance()
            values = {**current, **changes}
            if "bg_image" in changes and changes["bg_image"] != current["bg_image"] and "bg_enabled" not in changes:
                del values["bg_enabled"]
            appearance, _ = _appearance(values, path.parent, strict=True)
            if "theme" not in changes and any(appearance[k] != current[k] for k in ("panel_color", "backdrop_color")):
                effective_color = appearance["panel_color"] or appearance["backdrop_color"]
                appearance["theme"] = "light" if _is_light_hex(effective_color) else "dark"
            if (DEFAULT_SETTINGS.keys() & changes.keys() or changes.get("llm_clear_api_key") is True
                    or changes.get("asr_clear_api_key") is True):
                stored = _sb().load_settings()
                updated = {**stored, **changes}
                for prefix, url_field, normalize in (
                        ("llm", "llm_base_url", normalize_chat_completions_url),
                        ("asr", "asr_api_base_url", normalize_audio_transcriptions_url)):
                    field = prefix + "_api_key"
                    key = changes.get(field)
                    if changes.get(prefix + "_clear_api_key") is True:
                        updated[field] = ""
                    elif not isinstance(key, str) or not key.strip():
                        updated[field] = stored[field]
                        if stored[field] and not _same_api_url(stored[url_field], updated[url_field], normalize):
                            if str(updated[url_field] or "").strip():
                                raise ValueError("接口地址已变更，请重新填写新服务的 API Key（或先清除旧密钥）")
                            updated[field] = ""
                if "stt_language" in changes:
                    updated["stt_language"] = normalize_stt_language(changes["stt_language"])
                self._select_asr_options(updated, changes, stored)
                validate_vocal_separator(updated["vocal_separator_model"], updated["vocal_separator_overlap"])
                clean = sanitize_settings(updated)
                if clean["llm_base_url"]:
                    normalize_chat_completions_url(clean["llm_base_url"])
                if clean["asr_api_base_url"]:
                    normalize_audio_transcriptions_url(clean["asr_api_base_url"])
                secrets = _api_secrets(clean)
                if any(_contains_api_key(clean[field], secrets) for field in (
                        "llm_base_url", "llm_model", "asr_api_base_url", "asr_api_model", "asr_model_path",
                        "vocal_separator_path", "vocal_separator_config_path")):
                    raise ValueError("接口地址、模型名称和路径不能包含 API Key")
                _sb().save_settings(clean)
                asr_changed = any(clean[name] != stored[name] for name in clean if name.startswith("asr_"))
                if asr_changed or clean["stt_language"] != stored["stt_language"]:
                    self._settings_epoch += 1
                if (clean["asr_api_key"] != stored["asr_api_key"]
                        or not _same_api_url(clean["asr_api_base_url"], stored["asr_api_base_url"],
                                             normalize_audio_transcriptions_url)):
                    cancel_before = self._asr_credentials_epoch = self._settings_epoch
                if asr_changed:
                    self._stop_stt_worker()
            path.parent.mkdir(parents=True, exist_ok=True)
            _sb()._atomic_json(path, appearance)
            theme_keys = ("theme", "surface_tint", "backdrop_color", "panel_color", "text_color")
            if self._on_theme_changed and any(current[k] != appearance[k] for k in theme_keys):
                self._on_theme_changed(appearance["theme"], appearance["backdrop_color"], appearance["text_color"])
            result = self.get_settings()
        if cancel_before is not None:
            # Queue producers acquire batch_lock before self.lock.
            self._cancel_remote_stt(cancel_before)
        return result

    def list_theme_presets(self) -> list[dict]:
        presets = []
        with self.lock:
            try:
                root = _sb()._plain_path(themes_dir()).resolve()
            except (ValueError, OSError):
                return presets
            for path in root.glob("*.json"):
                try:
                    if not _sb()._linked(path) and path.is_file():
                        presets.append(_preset_metadata(path, _read_preset(path)))
                except (ValueError, OSError, RecursionError):
                    continue
        return sorted(presets, key=lambda preset: (preset["name"].casefold(), preset["file"]))

    def save_theme_preset(self, data: dict) -> dict:
        cleaned = _clean_theme_preset(data)
        with self.lock:
            root = _sb()._plain_path(themes_dir()).resolve()
            root.mkdir(parents=True, exist_ok=True)
            for path in root.glob("*.json"):
                try:
                    if not _sb()._linked(path) and path.is_file() and _read_preset(path).get("name") == cleaned["name"]:
                        dest = _preset_path(path.name)
                        break
                except (ValueError, OSError, RecursionError):
                    continue
            else:
                base_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", cleaned["name"]).strip(" .") or "_"
                if PureWindowsPath(base_stem + ".json").is_reserved():
                    base_stem = "_" + base_stem
                dest = _preset_path(base_stem + ".json")
                suffix = 2
                while dest.exists():
                    dest = _preset_path(f"{base_stem}_{suffix}.json")
                    suffix += 1
            stem = dest.stem
            assets = _sb()._relative(root, "assets")
            content = None
            enabled = False
            if data.get("bg_image_data"):
                ext, content = _decode_image_data_uri(data["bg_image_data"])
                enabled = bool(data.get("bg_enabled", True))
            elif bool(data.get("include_background", True)):
                current, image = self._read_appearance()
                if image and (current["bg_enabled"] or data.get("bg_enabled") is True):
                    ext, content = image.suffix.lower(), _image_file(image)
                    enabled = True

            obsolete = {p for p in assets.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
                        and p.with_suffix("") == assets / stem}
            relative = ""
            if content is not None:
                relative = f"assets/{stem}{ext}"
                image = _sb()._relative(root, relative)
                assets.mkdir(exist_ok=True)
                _atomic_image(image, content)
                obsolete.discard(image)
            cleaned.update(bg_image=relative, bg_enabled=enabled)
            _sb()._atomic_json(dest, cleaned)
            _remove_unused_assets(root, obsolete)
            return {**cleaned, "file": dest.name, "has_bg_image": bool(relative)}

    def apply_theme_preset(self, filename: str) -> dict:
        with self.lock:
            path = _preset_path(filename)
            raw = _read_preset(path)
            inline = raw.get("bg_image_data")
            content = None
            if inline:
                ext, content = _decode_image_data_uri(inline)
            preset = _preset_metadata(path, raw, valid_inline=content is not None)
            if content is None and preset["bg_image"]:
                image = _preset_image_path(path.parent, preset["bg_image"])
                ext, content = image.suffix.lower(), _image_file(image)

            changes = {key: preset[key] for key in ("theme", "accent_color", "wave_color", "backdrop_color",
                                                     "panel_color", "text_color",
                                                     "bg_opacity", "panel_opacity", "bg_blur", "bg_brightness")}
            changes.update(surface_tint=preset["backdrop_color"], accent_preset=filename, bg_enabled=False)
            if content is not None:
                root = _sb()._plain_path(_sb().settings_path().parent).resolve()
                dest = _sb()._relative(root, f"custom_background{ext}")
                _atomic_image(dest, content)
                self._bg_seq += 1
                changes.update(bg_image=dest.name, bg_enabled=preset["bg_enabled"])
            settings = self.set_settings(changes)
            if content is not None:
                _remove_background_files(root, keep=dest)
            return {"preset": preset, "settings": settings}

    def delete_theme_preset(self, filename: str) -> dict:
        with self.lock:
            path = _preset_path(filename)
            try:
                image = _preset_image_path(path.parent, _read_preset(path).get("bg_image"))
            except (FileNotFoundError, ValueError, RecursionError):
                image = None
            path.unlink(missing_ok=True)
            if image:
                _remove_unused_assets(path.parent, {image})
            return {"deleted": filename}

    def import_theme_preset(self, source_path: str) -> dict:
        source = _sb()._plain_path(_sb()._path(source_path))
        if source.suffix.lower() != ".json" or not source.is_file():
            raise ValueError("请选择 JSON 预设文件")
        with self.lock:
            raw = _read_preset(source)
            if not raw.get("bg_image_data"):
                image = _preset_image_path(source.parent, raw.get("bg_image"))
                if image:
                    raw["bg_image_data"] = _encode_image_data_uri(image)
            saved = self.save_theme_preset({**raw, "include_background": False})
            return self.apply_theme_preset(saved["file"])

    def export_theme_preset(self, dest_path: str, data: dict) -> dict:
        dest = _sb()._plain_path(_sb()._path(dest_path))
        if dest.suffix.lower() != ".json":
            raise ValueError("外观预设导出路径必须为 .json 文件")
        with self.lock:
            include = bool(data.get("include_background", True))
            name = data.get("name")
            if name is not None and not isinstance(name, str):
                raise ValueError("外观预设名称须为字符串")
            name = (name or "").strip()
            payload = ""
            if data.get("file"):
                path = _preset_path(data["file"])
                raw = _read_preset(path)
                cleaned = _clean_theme_preset({**raw, "name": name or raw.get("name")})
                if include and raw.get("bg_image_data"):
                    _decode_image_data_uri(raw["bg_image_data"])
                    payload = raw["bg_image_data"]
                elif include:
                    image = _preset_image_path(path.parent, raw.get("bg_image"))
                    if image and image.is_file():
                        payload = _encode_image_data_uri(image)
            else:
                current, image = self._read_appearance()
                active = current["accent_preset"]
                if active and not name:
                    for preset in self.list_theme_presets():
                        if active in (preset["file"], preset["name"]):
                            name = preset["name"]
                            break
                cleaned = _clean_theme_preset({**current, **data, "name": name or dest.stem})
                if include and image and current["bg_enabled"]:
                    payload = _encode_image_data_uri(image)
            cleaned["bg_enabled"] = bool(payload)
            if payload:
                cleaned["bg_image_data"] = payload
            _sb()._atomic_json(dest, cleaned)
            return {"path": str(dest), "has_bg_image": bool(payload)}

    def get_background_image_path(self) -> Path | None:
        with self.lock:
            _, image = self._read_appearance()
            return image

    def set_background_image(self, source_path: str | Path) -> dict:
        source = _sb()._path(source_path)
        parts = source.parts[1:] if source.anchor else source.parts
        if any(":" in part for part in parts) or _sb()._linked(source) or any(_sb()._linked(p) for p in source.parents):
            raise ValueError("背景图片不支持链接或数据流路径")
        ext = source.suffix.lower()
        if ext not in IMAGE_EXTENSIONS or not source.is_file():
            raise ValueError("请选择 PNG、JPEG、WebP 或 BMP 图片文件")
        if source.stat().st_size > _MAX_IMAGE_BYTES:
            raise ValueError("背景图片不能超过 25 MB")
        with self.lock:
            root = _sb().settings_path().parent.resolve()
            root.mkdir(parents=True, exist_ok=True)
            dest = root / f"custom_background{ext}"
            fd, temp = tempfile.mkstemp(dir=root, suffix=".tmp")
            try:
                with _sb().os.fdopen(fd, "wb") as output, source.open("rb") as stream:
                    header = stream.read(12)
                    _check_image_header(ext, header)
                    output.write(header)
                    while block := stream.read(256 * 1024):
                        if output.tell() + len(block) > _MAX_IMAGE_BYTES:
                            raise ValueError("背景图片不能超过 25 MB")
                        output.write(block)
                _sb().os.replace(temp, dest)
                self._bg_seq += 1
            finally:
                Path(temp).unlink(missing_ok=True)
            settings = self.set_settings({"bg_image": dest.name, "bg_enabled": True})
            _remove_background_files(root, keep=dest)
            return settings

    def clear_background_image(self) -> dict:
        with self.lock:
            self._bg_seq += 1
            settings = self.set_settings({"bg_image": "", "bg_enabled": False})
            _remove_background_files(_sb().settings_path().parent)
            return settings

    @staticmethod
    def _asr_public_config(settings):
        return {"base_url": settings["asr_api_base_url"], "model": settings["asr_api_model"]}

    @staticmethod
    def _asr_api_settings(settings, overrides=None):
        overrides = overrides or {}
        base_url = str(overrides.get("base_url") or overrides.get("asr_api_base_url")
                       or settings["asr_api_base_url"]).strip()
        model = str(overrides.get("model") or overrides.get("asr_api_model") or settings["asr_api_model"]).strip()
        key = str(overrides.get("api_key") or overrides.get("asr_api_key") or "").strip()
        if not key and base_url and not _same_api_url(
                base_url, settings["asr_api_base_url"], normalize_audio_transcriptions_url):
            raise ValueError("测试其他 ASR 接口时请重新填写 API Key")
        return validate_asr_api_config(dict(base_url=base_url, model=model, api_key=key or settings["asr_api_key"]))

    def test_asr_api(self, data):
        return _sb().test_asr_api_connection(**self._asr_api_settings(_sb().load_settings(), data))
