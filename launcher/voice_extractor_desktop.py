from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

_LAUNCHER_DIR = str(Path(__file__).resolve().parent)
if _LAUNCHER_DIR not in sys.path:
    sys.path.insert(0, _LAUNCHER_DIR)

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)


def _install_early_excepthook() -> None:
    import traceback

    def _hook(exc_type, exc_value, exc_tb) -> None:
        try:
            base = (
                Path(sys.executable).resolve().parent
                if getattr(sys, "frozen", False)
                else Path(__file__).resolve().parent.parent
            )
            log_dir = base / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            with (log_dir / "desktop_crash.log").open("a", encoding="utf-8") as fh:
                fh.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
                fh.write("".join(traceback.format_exception(exc_type, exc_value, exc_tb)))
        except OSError:
            pass
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook


_install_early_excepthook()

from launcher.app_updater import (
    UpdatePlan,
    compute_update_plan,
    fetch_remote_manifest,
    format_bytes,
    local_version_info,
    relaunch_application,
)
from launcher.desktop_bootstrap import (
    APP_VERSION,
    BootstrapContext,
    CUDA_OFFICIAL_URL,
    PYTORCH_OFFICIAL_URL,
    finalize_inspected_context,
    inspect_installation,
    install_python_runtime,
    load_cached_context,
    prepare_context,
    prepare_portable_context,
    suggested_install_root,
)
from launcher.desktop_settings import load_settings
from launcher.desktop_theme import (
    COLORS,
    FONT_MONO,
    FONT_UI,
    apply_dark_titlebar,
    apply_studio_theme,
    enable_windows_dpi_awareness,
    scaled,
)
from launcher.desktop_widgets import ScrollableForm, StatCard


CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
_WORKER_JOB_HANDLE: int | None = None


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.wintypes.DWORD),
        ("SchedulingClass", ctypes.wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _bind_kill_on_close_job(process: subprocess.Popen) -> None:
    """Attach child worker process to a Windows Job Object so it terminates with the GUI."""
    global _WORKER_JOB_HANDLE
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        if _WORKER_JOB_HANDLE is None:
            handle = kernel32.CreateJobObjectW(None, None)
            if not handle:
                return
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = kernel32.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info))
            if not ok:
                kernel32.CloseHandle(handle)
                return
            _WORKER_JOB_HANDLE = handle
        proc_handle = getattr(process, "_handle", None)
        if proc_handle:
            kernel32.AssignProcessToJobObject(_WORKER_JOB_HANDLE, int(proc_handle))
    except Exception:
        pass
MAX_LOG_LINES = 1500
AUDIO_TYPES = (
    ("音频文件", "*.wav *.mp3 *.flac *.m4a *.aac *.ogg *.wma"),
    ("全部文件", "*.*"),
)
MEDIA_TYPES = (
    (
        "音频或视频",
        "*.wav *.mp3 *.flac *.m4a *.aac *.ogg *.wma *.mp4 *.mkv *.avi *.mov *.webm *.m4v",
    ),
    ("全部文件", "*.*"),
)


class VoiceExtractorDesktop:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(f"Voice Extractor {APP_VERSION} · Studio Desktop")
        sw = max(1080, self.root.winfo_screenwidth())
        sh = max(720, self.root.winfo_screenheight())
        win_w = min(scaled(self.root, 1320), max(1080, sw - 60))
        win_h = min(scaled(self.root, 860), max(720, sh - 80))
        self.root.geometry(f"{win_w}x{win_h}")
        self.root.minsize(min(scaled(self.root, 1080), win_w), min(scaled(self.root, 720), win_h))
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.context: BootstrapContext | None = None
        self.worker_process: subprocess.Popen[str] | None = None
        self.boot_running = False
        self.scan_running = False
        self.running_job = False
        self.closing = False
        self.last_result: dict[str, object] = {}
        self.last_scan_result: dict[str, object] = {}
        self.job_log_path: Path | None = None
        self.runtime_dialog: tk.Toplevel | None = None
        self._job_started_at: float = 0.0
        self._main_sash_initialized = False

        self.target_roles: list[dict[str, object]] = [{"name": "角色 1", "references": []}]
        self.active_target_role_idx: int = 0
        self.references: list[str] = self.target_roles[0]["references"]  # type: ignore[assignment]
        self.targets: list[str] = []
        self.subtitles: dict[str, str] = {}
        self.audio_tracks: dict[str, int] = {}
        self.media_probes: dict[str, dict[str, list[dict]]] = {}
        self.negative_roles: list[list[str]] = []

        initial_install_root = suggested_install_root()
        self._initial_install_root = initial_install_root
        ver_info = local_version_info(initial_install_root)
        self.active_version = str(ver_info["version"])
        self.active_build = int(ver_info["build"])
        self.root.title(f"Voice Extractor v{self.active_version} · Studio Desktop")
        self._cached_update_plan: UpdatePlan | None = None
        self.updater_dialog = None
        self._bg_update_checked = False
        try:
            cached_context = load_cached_context(initial_install_root)
        except Exception:
            cached_context = None

        prefs = load_settings()
        self.install_root_var = tk.StringVar(value=str(initial_install_root))
        self.python_var = tk.StringVar(
            value=str(cached_context.python) if cached_context else "等待完整扫描……"
        )
        self.setup_summary_var = tk.StringVar(value="正在扫描本地环境……")
        self.setup_status_var = tk.StringVar(value="准备检查")
        self.main_status_var = tk.StringVar(value="等待任务 · 纯声学 + 字幕双路就绪")
        self.output_root_var = tk.StringVar(
            value=str(cached_context.layout.output) if cached_context else str(initial_install_root / "output")
        )
        self.threshold_var = tk.DoubleVar(value=float(prefs.get("speaker_threshold", 0.68)))
        self.silence_min_var = tk.DoubleVar(value=float(prefs.get("silence_min_seconds", 0.20)))
        self.silence_max_var = tk.DoubleVar(value=float(prefs.get("silence_max_seconds", 0.85)))
        self.overlap_var = tk.BooleanVar(value=bool(prefs.get("use_overlap_detector", True)))
        self.singing_var = tk.BooleanVar(value=bool(prefs.get("use_singing_detector", True)))
        self.branch_validation_var = tk.BooleanVar(value=bool(prefs.get("branch_validation", False)))
        self.all_sentences_var = tk.BooleanVar(value=bool(prefs.get("export_all_sentences", False)))
        self.video_segments_var = tk.BooleanVar(value=bool(prefs.get("export_video_clips", False)))
        self.cleanup_work_var = tk.BooleanVar(value=bool(prefs.get("cleanup_work", False)))
        self.export_rate_var = tk.StringVar(value=str(prefs.get("export_sample_rate", 16000)))
        self.cluster_bootstrap_var = tk.BooleanVar(value=False)
        self.normalize_lufs_var = tk.BooleanVar(value=bool(prefs.get("normalize_lufs", True)))
        self.export_all_speakers_var = tk.BooleanVar(value=bool(prefs.get("export_all_speakers", False)))
        self.role_name_var = tk.StringVar(value="角色 1")
        self.role_selector_var = tk.StringVar(value="1. 角色 1 (0 段)")
        self.ref_mode_hint_var = tk.StringVar(value="留空 = 无参考自动发现全片非排除人物；“排除人物”栏仍有效且全局硬剔除")
        self.subtitle_status_var = tk.StringVar(value="字幕：未绑定（同目录同名自动发现）")

        apply_studio_theme(self.root)
        apply_dark_titlebar(self.root)
        self.container = ttk.Frame(self.root, padding=0)
        self.container.pack(fill="both", expand=True)
        self._build_setup_page()
        self._build_main_page()
        self.main_page.pack_forget()
        self._append_setup_log(f"Voice Extractor {APP_VERSION} 桌面工作台")
        if cached_context is not None:
            self._show_main(cached_context, from_cache=True)
        else:
            self.root.after(150, self._start_scan)
        self.root.after(100, self._poll_events)

    def _build_setup_page(self) -> None:
        self.setup_page = ttk.Frame(self.container, padding=(42, 30))
        self.setup_page.pack(fill="both", expand=True)

        ttk.Label(self.setup_page, text="环境检查与首次初始化", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            self.setup_page,
            text="首次启动将验证 Python 运行环境、媒体工具与全套声纹/分离/语音识别模型。",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(4, 18))

        card = ttk.Frame(self.setup_page, style="Card.TFrame", padding=22)
        card.pack(fill="both", expand=True)
        card.columnconfigure(1, weight=1)
        card.rowconfigure(6, weight=1)

        ttk.Label(card, text="程序所在目录", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 6))
        ttk.Label(card, textvariable=self.install_root_var, style="CardText.TLabel").grid(
            row=1, column=0, columnspan=3, sticky="w"
        )

        ttk.Label(card, text="Python 运行环境（仅检测 EXE 所在目录）", style="CardTitle.TLabel").grid(
            row=2, column=0, sticky="w", pady=(16, 6)
        )
        ttk.Entry(card, textvariable=self.python_var, state="readonly").grid(row=3, column=0, columnspan=3, sticky="ew")
        ttk.Label(
            card,
            text="环境检查仅检测当前 EXE 所在文件夹（resource/）内的便携 Python、工具与模型，不扫描外部目录或系统注册表。",
            style="CardMuted.TLabel",
            wraplength=980,
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(5, 0))

        ttk.Label(card, textvariable=self.setup_summary_var, style="CardText.TLabel", justify="left", wraplength=980).grid(
            row=5, column=0, columnspan=3, sticky="ew", pady=(16, 10)
        )

        log_frame = ttk.Frame(card, style="Card.TFrame")
        log_frame.grid(row=6, column=0, columnspan=3, sticky="nsew")
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.setup_log = tk.Text(
            log_frame,
            height=13,
            relief="flat",
            background=COLORS["console_bg"],
            foreground=COLORS["console_fg"],
            insertbackground="white",
            font=(FONT_MONO, 9),
            padx=12,
            pady=10,
            state="disabled",
        )
        setup_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.setup_log.yview)
        self.setup_log.configure(yscrollcommand=setup_scroll.set)
        self.setup_log.grid(row=0, column=0, sticky="nsew")
        setup_scroll.grid(row=0, column=1, sticky="ns")

        self.setup_progress = ttk.Progressbar(card, maximum=100)
        self.setup_progress.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(14, 6))
        ttk.Label(card, textvariable=self.setup_status_var, style="CardText.TLabel").grid(row=8, column=0, sticky="w")
        button_row = ttk.Frame(card, style="Card.TFrame")
        button_row.grid(row=8, column=1, columnspan=2, sticky="e")
        self.rescan_button = ttk.Button(button_row, text="重新扫描", command=self._start_scan)
        self.rescan_button.pack(side="left", padx=(0, 8))
        ttk.Button(button_row, text="🔄 检查更新", command=self._open_updater_dialog).pack(side="left", padx=(0, 8))
        self.runtime_help_button = ttk.Button(
            button_row, text="PyTorch / CUDA 官网", command=self._show_runtime_requirement_dialog, state="disabled"
        )
        self.runtime_help_button.pack(side="left", padx=(0, 8))
        ttk.Button(button_row, text="退出", command=self._on_close).pack(side="left", padx=(0, 8))
        self.install_button = ttk.Button(
            button_row, text="等待扫描", style="Accent.TButton", command=self._continue_setup, state="disabled"
        )
        self.install_button.pack(side="left")

    def _build_main_page(self) -> None:
        self.main_page = ttk.Frame(self.container, padding=(22, 16))

        # ── Studio Top Header ──
        header = ttk.Frame(self.main_page)
        header.pack(fill="x", pady=(0, 12))
        brand = ttk.Frame(header)
        brand.pack(side="left", fill="x", expand=True)
        title_line = ttk.Frame(brand)
        title_line.pack(anchor="w")
        ttk.Label(title_line, text="Voice Extractor", style="Title.TLabel").pack(side="left")
        self.version_badge = tk.Label(
            title_line,
            text=f"v{self.active_version} · 纯声学 + 字幕双路",
            bg=COLORS["accent_soft"],
            fg=COLORS["accent_hover"],
            font=(FONT_MONO, 8, "bold"),
            padx=8,
            pady=3,
        )
        self.version_badge.pack(side="left", padx=(10, 0), pady=(4, 0))
        ttk.Label(
            brand,
            text="目标人物高精度语音提取、波形复核与干净数据集导出工作台",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        actions = ttk.Frame(header)
        actions.pack(side="right", anchor="center")
        ttk.Button(actions, text="📁 打开输出目录", command=self._open_output_root).pack(side="right")
        self.update_button = ttk.Button(actions, text="🔄 检查更新", command=self._open_updater_dialog)
        self.update_button.pack(side="right", padx=(0, 8))

        # ── Main 3-Tab Notebook ──
        self.main_notebook = ttk.Notebook(self.main_page)
        self.main_notebook.pack(fill="both", expand=True)

        extract_tab = ttk.Frame(self.main_notebook, padding=(0, 4, 0, 0))
        self.main_notebook.add(extract_tab, text="  ⚡ 提取工作台  ")

        body = ttk.Panedwindow(extract_tab, orient="horizontal")
        body.pack(fill="both", expand=True)

        controls_form = ScrollableForm(body, padding=14)
        self.controls_canvas = controls_form.canvas
        results = ttk.Frame(body, style="Card.TFrame", padding=16)
        body.add(controls_form, weight=3)
        body.add(results, weight=4)

        def init_sash(event):
            if not self._main_sash_initialized and event.width > 500:
                self._main_sash_initialized = True
                body.sashpos(0, max(scaled(self.root, 450), round(event.width * 0.42)))

        body.bind("<Configure>", init_sash)

        self._build_input_controls(controls_form.body)
        self._build_results_panel(results)

        from launcher.desktop_review_tab import DesktopReviewTab
        from launcher.desktop_settings_tab import DesktopSettingsTab

        output_base = self._default_output_root()
        self.review_tab = DesktopReviewTab(
            self.main_notebook,
            self.root,
            output_base,
            set_references=self._use_discovered_references,
        )
        self.settings_tab = DesktopSettingsTab(
            self.main_notebook,
            self.root,
            on_settings_saved=self._apply_saved_preferences,
            work_dir_provider=lambda: self.context.layout.work if self.context else suggested_install_root() / "work",
            output_dir_provider=self._current_output_root,
            logs_dir_provider=lambda: self.context.layout.logs if self.context else suggested_install_root() / "logs",
            is_busy_provider=lambda: self.running_job,
            check_updates_callback=self._open_updater_dialog,
            version_text_provider=lambda: f"当前版本：v{self.active_version}（Build {self.active_build}）",
        )

    def _apply_saved_preferences(self, prefs: dict[str, object]) -> None:
        self.threshold_var.set(float(prefs.get("speaker_threshold", 0.68)))
        self.silence_min_var.set(float(prefs.get("silence_min_seconds", 0.20)))
        self.silence_max_var.set(float(prefs.get("silence_max_seconds", 0.85)))
        self.export_rate_var.set(str(prefs.get("export_sample_rate", 16000)))
        self.branch_validation_var.set(bool(prefs.get("branch_validation", False)))
        self.cleanup_work_var.set(bool(prefs.get("cleanup_work", False)))
        self.review_tab.apply_preferences(prefs)

    def _list_card(
        self,
        parent: ttk.Frame,
        title: str,
        count_var: tk.StringVar,
        add_command,
        remove_command,
        clear_command,
    ) -> tuple[tk.Listbox, ttk.Frame]:
        frame = ttk.Frame(parent, style="Card.TFrame")
        title_row = ttk.Frame(frame, style="Card.TFrame")
        title_row.pack(fill="x", pady=(0, 6))
        ttk.Label(title_row, text=title, style="CardTitle.TLabel").pack(side="left")
        ttk.Label(title_row, textvariable=count_var, style="CardMuted.TLabel").pack(side="left", padx=(8, 0))
        ttk.Button(title_row, text="添加", width=5, command=add_command).pack(side="right")
        ttk.Button(title_row, text="移除", width=5, command=remove_command).pack(side="right", padx=5)
        ttk.Button(title_row, text="清空", width=5, command=clear_command).pack(side="right")
        listbox = tk.Listbox(
            frame,
            height=4,
            selectmode="extended",
            relief="flat",
            borderwidth=0,
            font=(FONT_UI, 9),
            activestyle="none",
        )
        listbox.pack(fill="both", expand=True)
        return listbox, frame

    def _build_input_controls(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        self.ref_count_var = tk.StringVar(value="0 段")
        self.target_count_var = tk.StringVar(value="0 个")

        self.reference_list, ref_frame = self._list_card(
            parent,
            "目标人物参考音频（留空 = 无参考自动发现）",
            self.ref_count_var,
            self._add_references,
            self._remove_references,
            self._clear_references,
        )
        ref_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 12))
        role_bar = ttk.Frame(ref_frame, style="Card.TFrame")
        role_bar.pack(fill="x", pady=(6, 0))
        ttk.Label(role_bar, text="角色名", style="CardMuted.TLabel").pack(side="left", padx=(0, 4))
        self.role_name_entry = ttk.Entry(role_bar, textvariable=self.role_name_var, width=11)
        self.role_name_entry.pack(side="left", padx=(0, 6))
        self.role_name_entry.bind("<FocusOut>", lambda _e: self._commit_role_name())
        self.role_name_entry.bind("<Return>", lambda _e: self._commit_role_name())
        self.role_name_entry.bind("<KeyRelease>", lambda _e: self._commit_role_name())
        self.role_selector_combo = ttk.Combobox(
            role_bar,
            textvariable=self.role_selector_var,
            state="readonly",
            width=16,
        )
        self.role_selector_combo.bind("<<ComboboxSelected>>", self._on_target_role_selected)
        ttk.Button(role_bar, text="+ 再抽一个角色", command=self._add_target_role).pack(side="left")
        self.delete_role_button = ttk.Button(
            role_bar, text="删当前角色", command=self._delete_target_role, state="disabled"
        )
        self.delete_role_button.pack(side="left", padx=(6, 0))
        ttk.Label(ref_frame, textvariable=self.ref_mode_hint_var, style="CardMuted.TLabel", anchor="w").pack(
            fill="x", pady=(4, 0)
        )

        self.target_list, target_frame = self._list_card(
            parent,
            "待提取音频 / 视频",
            self.target_count_var,
            self._add_targets,
            self._remove_targets,
            self._clear_targets,
        )
        target_frame.grid(row=1, column=0, sticky="nsew", pady=(0, 12))
        self.target_list.configure(exportselection=False)
        self.target_list.bind("<<ListboxSelect>>", lambda _event: self._refresh_subtitle_status())

        subtitle_row = ttk.Frame(target_frame, style="Card.TFrame")
        subtitle_row.pack(fill="x", pady=(6, 0))
        ttk.Button(subtitle_row, text="导入文件夹", command=self._add_target_folder).pack(side="left", padx=(0, 6))
        ttk.Button(subtitle_row, text="绑定字幕 (ASS/SRT)", command=self._bind_subtitle).pack(side="left")
        ttk.Button(subtitle_row, text="移除字幕", command=self._remove_subtitles).pack(side="left", padx=6)
        ttk.Button(subtitle_row, text="切换音轨", command=self._select_target_audio_track).pack(side="left")
        ttk.Label(target_frame, textvariable=self.subtitle_status_var, style="CardMuted.TLabel", anchor="w").pack(
            fill="x", pady=(4, 0)
        )

        exclusion = ttk.LabelFrame(parent, text=" 排除人物参考（可选，降低相近声线误收） ", padding=10)
        exclusion.grid(row=2, column=0, sticky="nsew", pady=(0, 12))
        exclusion.columnconfigure(0, weight=1)
        exclusion.columnconfigure(1, weight=2)
        exclusion.rowconfigure(1, weight=1)
        role_buttons = ttk.Frame(exclusion, style="Card.TFrame")
        role_buttons.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        ttk.Button(role_buttons, text="+ 人物", width=7, command=self._add_negative_role).pack(side="left")
        ttk.Button(role_buttons, text="删人物", width=7, command=self._delete_negative_role).pack(side="left", padx=5)
        ttk.Button(role_buttons, text="+ 音频", width=7, command=self._add_negative_files).pack(side="left")
        ttk.Button(role_buttons, text="移音频", width=7, command=self._remove_negative_files).pack(side="left", padx=5)

        self.role_list = tk.Listbox(exclusion, height=3, exportselection=False, relief="flat", font=(FONT_UI, 9))
        self.role_list.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        self.role_list.bind("<<ListboxSelect>>", lambda _event: self._refresh_role_files())
        self.role_file_list = tk.Listbox(
            exclusion, height=3, selectmode="extended", exportselection=False, relief="flat", font=(FONT_UI, 9)
        )
        self.role_file_list.grid(row=1, column=1, sticky="nsew")

        options = ttk.LabelFrame(parent, text=" 提取设置（自动运行纯声学 + 字幕双路） ", padding=12)
        options.grid(row=3, column=0, sticky="nsew")
        for column in range(4):
            options.columnconfigure(column, weight=1)

        ttk.Checkbutton(options, text="过滤多人重叠", variable=self.overlap_var).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(options, text="过滤有人唱歌", variable=self.singing_var).grid(row=0, column=2, columnspan=2, sticky="w")
        ttk.Checkbutton(options, text="输出全部单句（另存其余单句）", variable=self.all_sentences_var).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(6, 0)
        )
        ttk.Checkbutton(options, text="同时输出视频片段", variable=self.video_segments_var).grid(
            row=1, column=2, columnspan=2, sticky="w", pady=(6, 0)
        )
        ttk.Checkbutton(options, text="双路合流追加声纹检验（更严格）", variable=self.branch_validation_var).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(6, 0)
        )
        ttk.Checkbutton(options, text="完成后自动清理中间缓存", variable=self.cleanup_work_var).grid(
            row=2, column=2, columnspan=2, sticky="w", pady=(6, 0)
        )

        ttk.Label(options, text="声纹阈值", style="CardText.TLabel").grid(row=3, column=0, sticky="w", pady=(10, 2))
        ttk.Spinbox(options, from_=0.50, to=0.90, increment=0.01, textvariable=self.threshold_var, width=8).grid(
            row=4, column=0, sticky="ew", padx=(0, 8)
        )
        ttk.Label(options, text="静音下限 (秒)", style="CardText.TLabel").grid(row=3, column=1, sticky="w", pady=(10, 2))
        ttk.Spinbox(options, from_=0.0, to=3.0, increment=0.05, textvariable=self.silence_min_var, width=8).grid(
            row=4, column=1, sticky="ew", padx=(0, 8)
        )
        ttk.Label(options, text="静音上限 (秒)", style="CardText.TLabel").grid(row=3, column=2, sticky="w", pady=(10, 2))
        ttk.Spinbox(options, from_=0.0, to=3.0, increment=0.05, textvariable=self.silence_max_var, width=8).grid(
            row=4, column=2, sticky="ew", padx=(0, 8)
        )
        ttk.Label(options, text="导出采样率", style="CardText.TLabel").grid(row=3, column=3, sticky="w", pady=(10, 2))
        ttk.Combobox(
            options,
            textvariable=self.export_rate_var,
            state="readonly",
            values=("16000", "24000", "32000", "44100", "48000"),
            width=8,
        ).grid(row=4, column=3, sticky="ew")

        ttk.Checkbutton(
            options,
            text="单集自适应扩充参考（簇级迭代，耗时增加）",
            variable=self.cluster_bootstrap_var,
        ).grid(row=5, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Checkbutton(
            options,
            text="响度标准化 (-23 LUFS / -1 dBTP，推荐直出训练)",
            variable=self.normalize_lufs_var,
        ).grid(row=5, column=2, columnspan=2, sticky="w", pady=(8, 0))
        self.export_all_check = ttk.Checkbutton(
            options,
            text="同时导出其余所有人物（除目标外，其余配角一并分类导出）",
            variable=self.export_all_speakers_var,
            command=self._update_run_mode_ui,
        )
        self.export_all_check.grid(row=6, column=0, columnspan=4, sticky="w", pady=(6, 0))

        output_frame = ttk.Frame(options, style="Card.TFrame")
        output_frame.grid(row=7, column=0, columnspan=4, sticky="ew", pady=(10, 0))
        output_frame.columnconfigure(0, weight=1)
        ttk.Label(output_frame, text="结果保存位置", style="CardText.TLabel").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 3))
        ttk.Entry(output_frame, textvariable=self.output_root_var).grid(row=1, column=0, sticky="ew", padx=(0, 6))
        ttk.Button(output_frame, text="选择", width=6, command=self._browse_output_root).grid(row=1, column=1)
        ttk.Button(output_frame, text="默认", width=6, command=self._reset_output_root).grid(row=1, column=2, padx=(6, 0))

    def _build_results_panel(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(2, weight=1)

        # ── 4 Live KPI Stat Cards ──
        kpi_row = ttk.Frame(parent, style="Card.TFrame")
        kpi_row.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        for col in range(4):
            kpi_row.columnconfigure(col, weight=1)
        self.kpi_accepted = StatCard(kpi_row, "目标保留句数", "0", accent=COLORS["emerald_fg"])
        self.kpi_accepted.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.kpi_duration = StatCard(kpi_row, "有效总时长", "0.0s", accent=COLORS["cyan_fg"])
        self.kpi_duration.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.kpi_rejected = StatCard(kpi_row, "舍弃 / 其余", "0", accent=COLORS["text_secondary"])
        self.kpi_rejected.grid(row=0, column=2, sticky="ew", padx=(0, 8))
        self.kpi_elapsed = StatCard(kpi_row, "任务耗时", "—", accent=COLORS["accent_hover"])
        self.kpi_elapsed.grid(row=0, column=3, sticky="ew")

        # ── Action & Progress Card ──
        status_box = ttk.Frame(parent, style="Card.TFrame")
        status_box.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        status_box.columnconfigure(0, weight=1)
        self.job_progress = ttk.Progressbar(status_box, maximum=100)
        self.job_progress.grid(row=0, column=0, columnspan=3, sticky="ew")
        ttk.Label(status_box, textvariable=self.main_status_var, style="CardText.TLabel").grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(6, 8)
        )
        btn_row = ttk.Frame(status_box, style="Card.TFrame")
        btn_row.grid(row=2, column=0, columnspan=3, sticky="ew")
        self.run_button = ttk.Button(
            btn_row,
            text="🔍 无参考 · 自动发现全片人物",
            style="Accent.TButton",
            command=self._start_job,
        )
        self.run_button.pack(side="left")
        self.resume_button = ttk.Button(
            btn_row, text="▶ 继续未完成批次", command=self._resume_incomplete_batch
        )
        self.resume_button.pack(side="left", padx=(8, 0))
        self.cancel_button = ttk.Button(
            btn_row, text="■ 中止任务", style="Danger.TButton", command=self._cancel_job, state="disabled"
        )
        self.cancel_button.pack(side="left", padx=(8, 0))
        self.goto_review_button = ttk.Button(
            btn_row, text="🎧 前往复核 →", style="Success.TButton", command=self._open_last_batch_in_review, state="disabled"
        )
        self.goto_review_button.pack(side="right")

        # ── Results Table ──
        columns = ("target", "text", "language", "duration", "score")
        self.result_tree = ttk.Treeview(parent, columns=columns, show="headings")
        headings = {"target": "目标文件", "text": "识别文本（双击打开音频）", "language": "语言", "duration": "时长", "score": "声纹分"}
        widths = {
            "target": scaled(self.root, 140),
            "text": scaled(self.root, 360),
            "language": scaled(self.root, 58),
            "duration": scaled(self.root, 68),
            "score": scaled(self.root, 72),
        }
        for column in columns:
            self.result_tree.heading(column, text=headings[column])
            self.result_tree.column(column, width=widths[column], anchor="w" if column in {"target", "text"} else "center")
        result_scroll = ttk.Scrollbar(parent, orient="vertical", command=self.result_tree.yview)
        self.result_tree.configure(yscrollcommand=result_scroll.set)
        self.result_tree.grid(row=2, column=0, sticky="nsew")
        result_scroll.grid(row=2, column=1, sticky="ns")
        self.result_tree.bind("<Double-1>", self._open_selected_result)

        # ── Bounded Run Console ──
        ttk.Label(parent, text="运行日志", style="CardTitle.TLabel").grid(row=3, column=0, sticky="w", pady=(12, 4))
        self.job_log = tk.Text(
            parent,
            height=7,
            relief="flat",
            background=COLORS["console_bg"],
            foreground=COLORS["console_fg"],
            insertbackground="white",
            font=(FONT_MONO, 9),
            padx=10,
            pady=8,
            state="disabled",
        )
        self.job_log.grid(row=4, column=0, columnspan=2, sticky="ew")

    def _open_last_batch_in_review(self) -> None:
        out = self.last_result.get("output_dir")
        if out:
            self.review_tab.select_batch_dir(Path(str(out)))
        else:
            self.review_tab.refresh_batches()
        self.main_notebook.select(self.review_tab.tab_frame)

    def _append_text(self, widget: tk.Text, message: str) -> None:
        widget.configure(state="normal")
        widget.insert("end", message.rstrip() + "\n")
        line_count = int(widget.index("end-1c").split(".")[0])
        if line_count > MAX_LOG_LINES:
            widget.delete("1.0", f"{line_count - MAX_LOG_LINES + 1}.0")
        widget.see("end")
        widget.configure(state="disabled")

    def _append_setup_log(self, message: str) -> None:
        self._append_text(self.setup_log, message)
        self._write_log("desktop.log", message)

    def _append_job_log(self, message: str) -> None:
        self._append_text(self.job_log, message)
        self._write_log("desktop.log", message)
        if self.job_log_path is not None:
            self._write_log(self.job_log_path.name, message)

    def _write_log(self, filename: str, message: str) -> None:
        try:
            if self.context is not None:
                log_root = self.context.layout.logs
            else:
                install_text = self.install_root_var.get().strip()
                if not install_text:
                    return
                install_root = Path(install_text).expanduser()
                if not install_root.exists():
                    return
                log_root = install_root / "logs"
            log_root.mkdir(parents=True, exist_ok=True)
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            with (log_root / filename).open("a", encoding="utf-8") as handle:
                handle.write(f"[{timestamp}] {message.rstrip()}\n")
        except OSError:
            pass

    def _browse_install_root(self) -> None:
        chosen = filedialog.askdirectory(
            title="选择 Voice Extractor 安装目录",
            initialdir=self.install_root_var.get() or str(Path.home()),
        )
        if chosen:
            self.install_root_var.set(chosen)
            self._start_scan()

    def _current_output_root(self) -> Path:
        value = self.output_root_var.get().strip()
        return Path(value).expanduser() if value else self._default_output_root()

    def _browse_output_root(self) -> None:
        chosen = filedialog.askdirectory(
            title="选择结果保存目录",
            initialdir=str(self._current_output_root()),
        )
        if chosen:
            self.output_root_var.set(chosen)
            self.review_tab.set_base_output_dir(Path(chosen))

    def _default_output_root(self) -> Path:
        if self.context is not None:
            return self.context.layout.output
        install_root = self.install_root_var.get().strip()
        if install_root:
            return Path(install_root).expanduser() / "output"
        return suggested_install_root() / "output"

    def _reset_output_root(self) -> None:
        default_dir = self._default_output_root()
        self.output_root_var.set(str(default_dir))
        self.review_tab.set_base_output_dir(default_dir)

    def _refresh_counts(self) -> None:
        refs = self._active_role_refs()
        total_refs = sum(len(r["references"]) for r in self.target_roles)
        active_roles = sum(1 for r in self.target_roles if r["references"])
        if len(self.target_roles) > 1:
            self.ref_count_var.set(f"{len(refs)} 段（共 {active_roles}/{len(self.target_roles)} 角色 · {total_refs} 段）")
        else:
            self.ref_count_var.set(f"{len(refs)} 段")
        self.target_count_var.set(f"{len(self.targets)} 个")
        self._refresh_role_selector()
        self._update_run_mode_ui()

    def _start_scan(self) -> None:
        if self.scan_running or self.boot_running:
            return
        if self.runtime_dialog is not None and self.runtime_dialog.winfo_exists():
            self.runtime_dialog.destroy()
        self.scan_running = True
        self.last_scan_result = {}
        self.install_button.configure(state="disabled", text="等待扫描")
        self.runtime_help_button.configure(state="disabled")
        self.rescan_button.configure(state="disabled")
        self.setup_summary_var.set("正在检查当前 EXE 所在目录，请稍候……")
        self.setup_status_var.set("正在检测当前文件夹内的便携运行环境、依赖和全部模型……")
        self.setup_progress.configure(value=3)
        install_root = (
            Path(sys.executable).resolve().parent
            if getattr(sys, "frozen", False)
            else Path(self.install_root_var.get().strip() or str(suggested_install_root())).expanduser()
        )
        self.install_root_var.set(str(install_root))

        def reporter(value: float, message: str) -> None:
            self.events.put(("scan_progress", (value, message)))

        def worker() -> None:
            try:
                result = inspect_installation(install_root, reporter=reporter)
                self.events.put(("scan_complete", result))
            except Exception as exc:
                self.events.put(("scan_error", str(exc)))

        threading.Thread(target=worker, name="desktop-scan", daemon=True).start()

    def _start_portable_install(self) -> None:
        self.boot_running = True
        self.install_button.configure(text="正在自动安装", state="disabled")
        self.rescan_button.configure(state="disabled")
        self.runtime_help_button.configure(state="disabled")
        self.setup_status_var.set("正在将缺失运行环境和模型补齐至当前目录（resource/）……")
        root = Path(sys.executable).resolve().parent

        def reporter(value: float, message: str) -> None:
            self.events.put(("boot_progress", (value, message)))

        def worker() -> None:
            try:
                context = prepare_portable_context(root, reporter)
                self.events.put(("boot_complete", context))
            except Exception as exc:
                self.events.put(("boot_error", str(exc)))

        threading.Thread(target=worker, name="portable-install", daemon=True).start()

    def _continue_setup(self) -> None:
        result = self.last_scan_result
        if not result.get("scan_complete"):
            self._start_scan()
            return
        if result.get("ready"):
            self._start_finalize_inspection()
            return
        if getattr(sys, "frozen", False):
            self._start_portable_install()
            return
        if result.get("python_install_required"):
            self._start_python_install()
            return
        if not result.get("runtime_ready"):
            self._show_runtime_requirement_dialog()
            return
        self._start_bootstrap()

    def _start_python_install(self) -> None:
        if self.boot_running:
            return
        self.boot_running = True
        self.install_button.configure(state="disabled")
        self.rescan_button.configure(state="disabled")
        self.runtime_help_button.configure(state="disabled")
        self.setup_status_var.set("正在安装官方 Python……")
        install_root = Path(self.install_root_var.get()).expanduser()

        def reporter(value: float, message: str) -> None:
            self.events.put(("boot_progress", (value, message)))

        def worker() -> None:
            try:
                python = install_python_runtime(install_root, reporter)
                self.events.put(("python_install_complete", python))
            except Exception as exc:
                self.events.put(("boot_error", str(exc)))

        threading.Thread(target=worker, name="desktop-python-install", daemon=True).start()

    def _start_bootstrap(self) -> None:
        if self.boot_running:
            return
        result = self.last_scan_result
        preferred_value = result.get("python")
        if not preferred_value or not result.get("runtime_ready"):
            self._show_runtime_requirement_dialog()
            return
        preferred = Path(str(preferred_value))
        self.boot_running = True
        self.install_button.configure(state="disabled")
        self.rescan_button.configure(state="disabled")
        self.runtime_help_button.configure(state="disabled")
        self.setup_status_var.set("正在检查并安装……")
        install_root = Path(self.install_root_var.get()).expanduser()

        def reporter(value: float, message: str) -> None:
            self.events.put(("boot_progress", (value, message)))

        def worker() -> None:
            try:
                context = prepare_context(install_root, preferred, reporter)
                self.events.put(("boot_complete", context))
            except Exception as exc:
                self.events.put(("boot_error", str(exc)))

        threading.Thread(target=worker, name="desktop-bootstrap", daemon=True).start()

    def _start_finalize_inspection(self) -> None:
        if self.boot_running:
            return
        result = self.last_scan_result
        if not result.get("ready"):
            return
        self.boot_running = True
        self.install_button.configure(state="disabled")
        self.rescan_button.configure(state="disabled")
        self.runtime_help_button.configure(state="disabled")
        self.setup_status_var.set("全部依赖已满足，正在保存永久缓存……")
        install_root = Path(self.install_root_var.get()).expanduser()

        def reporter(value: float, message: str) -> None:
            self.events.put(("boot_progress", (value, message)))

        def worker() -> None:
            try:
                context = finalize_inspected_context(install_root, result, reporter)
                self.events.put(("boot_complete", context))
            except Exception as exc:
                self.events.put(("boot_error", str(exc)))

        threading.Thread(target=worker, name="desktop-cache-finalize", daemon=True).start()

    def _prompt_install_missing(self) -> None:
        result = self.last_scan_result
        if not result.get("scan_complete") or result.get("ready"):
            return
        missing = [getattr(item, "label", str(item)) for item in result.get("missing", [])]
        missing.extend(str(value) for value in result.get("supplementary_missing", []))
        detail = "、".join(missing) if missing else "部分运行依赖"
        size = int(result.get("missing_mb", 0))
        message = f"检测到缺失依赖：{detail}。"
        if size:
            message += f"\n预计下载约 {size / 1024:.2f} GB。"
        message += "\n\n是否现在安装缺失项？"
        if messagebox.askyesno("安装缺失依赖", message):
            self._continue_setup()
        else:
            self.setup_status_var.set("已取消安装；可稍后点击“安装缺失项”")

    def _show_runtime_requirement_dialog(self) -> None:
        result = self.last_scan_result
        if not result.get("scan_complete"):
            return
        if self.runtime_dialog is not None and self.runtime_dialog.winfo_exists():
            self.runtime_dialog.lift()
            self.runtime_dialog.focus_force()
            return
        runtime = result.get("runtime")
        states = result.get("python_states", [])
        if not isinstance(runtime, dict):
            runtime = next((item for item in states if isinstance(item, dict) and item.get("runnable")), {})
        if result.get("python_install_required"):
            reason = "完整扫描已结束：没有找到可运行的 Python。\n可以自动安装官方 Python 3.9.13；安装后会再次完整扫描。"
        else:
            missing = []
            if not runtime.get("torch"):
                missing.append("PyTorch")
            if not runtime.get("torchaudio"):
                missing.append("torchaudio")
            if not runtime.get("cuda_available"):
                missing.append("可用 CUDA")
            reason = (
                "完整扫描已结束，但当前运行环境缺少："
                + "、".join(missing or ["可用的 CUDA/PyTorch 组合"])
                + "。\n本工具不会自动替换已有 CUDA/PyTorch。"
            )
        dialog = tk.Toplevel(self.root)
        self.runtime_dialog = dialog
        dialog.title("CUDA / PyTorch 环境未就绪")
        dialog.configure(bg=COLORS["bg"])
        dialog.resizable(False, False)
        dialog.transient(self.root)
        apply_dark_titlebar(dialog)
        frame = ttk.Frame(dialog, padding=22)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="运行环境需要处理", font=(FONT_UI, 13, "bold")).pack(anchor="w")
        ttk.Label(frame, text=reason, justify="left", wraplength=580).pack(anchor="w", pady=(10, 16))
        buttons = ttk.Frame(frame)
        buttons.pack(fill="x")
        if result.get("python_install_required"):
            ttk.Button(
                buttons,
                text="自动安装 Python",
                style="Accent.TButton",
                command=lambda: (dialog.destroy(), self._start_python_install()),
            ).pack(side="left", padx=(0, 8))
        ttk.Button(buttons, text="PyTorch 官网", command=lambda: webbrowser.open(PYTORCH_OFFICIAL_URL, new=2)).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(buttons, text="CUDA 官网", command=lambda: webbrowser.open(CUDA_OFFICIAL_URL, new=2)).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(buttons, text="退出", command=self._on_close).pack(side="right")
        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.grab_set()

    def _show_main(self, context: BootstrapContext, from_cache: bool = False) -> None:
        self.context = context
        self.output_root_var.set(str(context.layout.output))
        self.review_tab.set_base_output_dir(context.layout.output)
        self.setup_page.pack_forget()
        self.main_page.pack(fill="both", expand=True)
        self.main_status_var.set("运行环境就绪 · 纯声学 + 字幕双路已启用")
        self._append_job_log(f"安装目录：{context.layout.root}")
        self._append_job_log(f"Python 环境：{context.python}")
        if from_cache:
            self._append_job_log("已命中环境缓存，快速进入工作台")
        if not self._bg_update_checked and bool(load_settings().get("check_updates_on_startup", True)):
            self._bg_update_checked = True
            self.root.after(2500, self._start_background_update_check)

    def _current_install_root(self) -> Path:
        return self.context.layout.root if self.context is not None else self._initial_install_root

    def _start_background_update_check(self) -> None:
        if self.closing:
            return
        root_dir = self._current_install_root()

        def worker() -> None:
            try:
                manifest = fetch_remote_manifest(timeout=8.0)
                plan = compute_update_plan(root_dir, manifest)
                if plan.has_update:
                    self.events.put(("bg_update_found", plan))
            except Exception:
                pass

        threading.Thread(target=worker, daemon=True).start()

    def _open_updater_dialog(self) -> None:
        from launcher.desktop_updater_dialog import UpdaterDialog

        if self.updater_dialog is not None and self.updater_dialog.win.winfo_exists():
            self.updater_dialog.win.lift()
            self.updater_dialog.win.focus_force()
            return
        plan = self._cached_update_plan
        self._cached_update_plan = None
        self.updater_dialog = UpdaterDialog(
            self.root,
            self._current_install_root(),
            is_busy_provider=lambda: self.running_job,
            on_relaunch_requested=self._relaunch_after_update,
            on_version_updated=self._on_version_updated,
            initial_plan=plan,
        )

    def _on_version_updated(self, new_version: str) -> None:
        info = local_version_info(self._current_install_root())
        self.active_version = str(info.get("version") or new_version)
        self.active_build = int(info.get("build") or self.active_build)
        self.root.title(f"Voice Extractor v{self.active_version} · Studio Desktop")
        self.version_badge.configure(text=f"v{self.active_version} · 纯声学 + 字幕双路")
        self.update_button.configure(text="🔄 重启生效", style="Accent.TButton")
        if hasattr(self.settings_tab, "version_info_var"):
            self.settings_tab.version_info_var.set(f"当前版本：v{self.active_version}（Build {self.active_build}）")

    def _relaunch_after_update(self) -> None:
        if self.running_job:
            messagebox.showwarning("任务运行中", "请先等待提取任务完成后再重启。", parent=self.root)
            return
        self.closing = True
        self.review_tab.flush_pending_save()
        self.review_tab.cleanup_temp_files()
        root_dir = self._current_install_root()
        relaunch_application(root_dir)
        self.root.destroy()

    def _add_paths(self, values: list[str], listbox: tk.Listbox, filetypes) -> None:
        selected = filedialog.askopenfilenames(filetypes=filetypes)
        for path in selected:
            normal = str(Path(path).resolve())
            if normal not in values:
                values.append(normal)
                listbox.insert("end", Path(normal).name)

    def _active_role_refs(self) -> list[str]:
        if not self.target_roles:
            self.target_roles = [{"name": "角色 1", "references": []}]
            self.active_target_role_idx = 0
        self.active_target_role_idx = max(0, min(self.active_target_role_idx, len(self.target_roles) - 1))
        refs = self.target_roles[self.active_target_role_idx]["references"]
        self.references = refs  # type: ignore[assignment]
        return refs  # type: ignore[return-value]

    def _refresh_role_selector(self) -> None:
        if not hasattr(self, "role_selector_combo"):
            return
        values = [
            f"{i}. {r['name']} ({len(r['references'])} 段)"
            for i, r in enumerate(self.target_roles, start=1)
        ]
        self.role_selector_combo.configure(values=values)
        self.role_selector_var.set(values[self.active_target_role_idx])
        if len(self.target_roles) >= 2:
            if not self.role_selector_combo.winfo_ismapped():
                self.role_selector_combo.pack(side="left", padx=(0, 6))
            self.delete_role_button.configure(state="normal")
        else:
            if self.role_selector_combo.winfo_ismapped():
                self.role_selector_combo.pack_forget()
            self.delete_role_button.configure(state="disabled")

    def _reload_active_role_view(self) -> None:
        refs = self._active_role_refs()
        self.role_name_var.set(str(self.target_roles[self.active_target_role_idx]["name"]))
        self.reference_list.delete(0, "end")
        for p in refs:
            self.reference_list.insert("end", Path(p).name)
        self._refresh_counts()

    def _commit_role_name(self) -> None:
        if not self.target_roles:
            return
        name = self.role_name_var.get().strip() or f"角色 {self.active_target_role_idx + 1}"
        self.target_roles[self.active_target_role_idx]["name"] = name
        self._refresh_role_selector()
        self._update_run_mode_ui()

    def _add_target_role(self) -> None:
        self._commit_role_name()
        next_idx = len(self.target_roles) + 1
        self.target_roles.append({"name": f"角色 {next_idx}", "references": []})
        self.active_target_role_idx = len(self.target_roles) - 1
        self._reload_active_role_view()

    def _delete_target_role(self) -> None:
        if len(self.target_roles) <= 1:
            return
        del self.target_roles[self.active_target_role_idx]
        self.active_target_role_idx = min(self.active_target_role_idx, len(self.target_roles) - 1)
        self._reload_active_role_view()

    def _on_target_role_selected(self, _event=None) -> None:
        self._commit_role_name()
        idx = self.role_selector_combo.current()
        if 0 <= idx < len(self.target_roles):
            self.active_target_role_idx = idx
            self._reload_active_role_view()

    def _update_run_mode_ui(self) -> None:
        if not hasattr(self, "run_button"):
            return
        active_roles = [r for r in self.target_roles if r["references"]]
        export_all = bool(self.export_all_speakers_var.get())
        if not active_roles:
            self.run_button.configure(text="🔍 无参考 · 自动发现全片人物")
            if hasattr(self, "export_all_check"):
                self.export_all_check.configure(
                    state="disabled",
                    text="同时导出其余所有人物（无参考模式自动导出全片）",
                )
            self.ref_mode_hint_var.set("留空 = 无参考自动发现全片非排除人物；“排除人物”栏仍有效且全局硬剔除")
        elif len(active_roles) == 1:
            if hasattr(self, "export_all_check"):
                self.export_all_check.configure(
                    state="normal",
                    text="同时导出其余所有人物（除目标外，其余配角一并分类导出）",
                )
            self.run_button.configure(
                text="▶ 开始提取（目标 + 其余人物）" if export_all else "▶ 开始提取"
            )
            self.ref_mode_hint_var.set("单角色高精度提取；点「+ 再抽一个角色」可同遍多抽")
        else:
            if hasattr(self, "export_all_check"):
                self.export_all_check.configure(
                    state="normal",
                    text="同时导出其余所有人物（除目标外，其余配角一并分类导出）",
                )
            self.run_button.configure(
                text=(
                    f"▶ 开始提取（{len(active_roles)} 个角色 + 其余人物）"
                    if export_all
                    else f"▶ 开始提取（{len(active_roles)} 个角色）"
                )
            )
            self.ref_mode_hint_var.set(
                f"单遍多角色模式：已配 {len(active_roles)} 个目标角色（共用全片干声与特征，自动互为排除项）"
            )

    def _add_references(self) -> None:
        refs = self._active_role_refs()
        self._add_paths(refs, self.reference_list, AUDIO_TYPES)
        self._refresh_counts()

    def _remove_references(self) -> None:
        refs = self._active_role_refs()
        self._remove_selected(self.reference_list, refs)
        self._refresh_counts()

    def _clear_references(self) -> None:
        refs = self._active_role_refs()
        self._clear_paths(self.reference_list, refs)
        self._refresh_counts()

    def _use_discovered_references(self, paths) -> None:
        refs = self._active_role_refs()
        refs[:] = list(dict.fromkeys(str(path) for path in paths))
        self.reference_list.delete(0, "end")
        for path in refs:
            self.reference_list.insert("end", Path(path).name)
        self._refresh_counts()
        self.main_notebook.select(0)

    def _probe_targets(self, paths: list[str]) -> None:
        from launcher.media_probe import (
            CONTAINER_MEDIA_SUFFIXES,
            probe_media_streams,
            select_default_audio_stream,
        )

        ffprobe = self.context.ffprobe if self.context is not None else None
        for raw_path in paths:
            p = Path(raw_path)
            if p.suffix.lower() not in CONTAINER_MEDIA_SUFFIXES:
                continue
            if raw_path in self.media_probes:
                continue
            info = probe_media_streams(p, ffprobe_path=ffprobe)
            self.media_probes[raw_path] = info
            audio_streams = info.get("audio") or []
            if len(audio_streams) > 1 and raw_path not in self.audio_tracks:
                chosen = select_default_audio_stream(audio_streams)
                if chosen is not None:
                    self.audio_tracks[raw_path] = int(chosen["stream_index"])

    def _add_targets(self) -> None:
        before = len(self.targets)
        self._add_paths(self.targets, self.target_list, MEDIA_TYPES)
        if len(self.targets) > before:
            self._probe_targets(self.targets[before:])
        self._refresh_target_list()
        self._refresh_counts()

    def _add_target_folder(self) -> None:
        folder = filedialog.askdirectory(title="选择包含待提取音频/视频的文件夹")
        if not folder:
            return
        exts = {ext.lstrip("*").lower() for ext in MEDIA_TYPES[0][1].split()}
        found = [
            str(p.resolve())
            for p in sorted(Path(folder).iterdir(), key=lambda x: x.name.lower())
            if p.is_file() and p.suffix.lower() in exts
        ]
        added: list[str] = []
        for normal in found:
            if normal not in self.targets:
                self.targets.append(normal)
                added.append(normal)
        if added:
            self._probe_targets(added)
        self._refresh_target_list()
        self._refresh_counts()

    def _select_target_audio_track(self) -> None:
        selection = self.target_list.curselection()
        if len(selection) != 1:
            messagebox.showinfo("选择目标文件", "请先选中一个多音轨视频文件，再切换音轨。")
            return
        target = self.targets[selection[0]]
        self._probe_targets([target])
        info = self.media_probes.get(target) or {}
        audio_streams = info.get("audio") or []
        if len(audio_streams) <= 1:
            messagebox.showinfo("单音轨文件", f"{Path(target).name} 只有 {len(audio_streams)} 条音轨，无需切换。")
            return
        dialog = tk.Toplevel(self.root)
        dialog.title(f"选择音轨 · {Path(target).name}")
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.configure(bg=COLORS["bg"])
        ttk.Label(dialog, text="请选择用于人声提取的音轨（默认优先日语正片轨）：", style="CardText.TLabel").pack(
            anchor="w", padx=14, pady=(12, 6)
        )
        lb = tk.Listbox(dialog, width=68, height=min(8, max(3, len(audio_streams))), relief="flat", font=(FONT_UI, 9))
        lb.pack(fill="both", expand=True, padx=14, pady=4)
        current_idx = self.audio_tracks.get(target)
        sel_pos = 0
        for pos, s in enumerate(audio_streams):
            lb.insert("end", str(s.get("label") or f"#{s['stream_index']}"))
            if current_idx is not None and int(s["stream_index"]) == int(current_idx):
                sel_pos = pos
        lb.selection_set(sel_pos)

        def confirm() -> None:
            cur = lb.curselection()
            if cur:
                self.audio_tracks[target] = int(audio_streams[cur[0]]["stream_index"])
                self._refresh_target_list()
            dialog.destroy()

        btn = ttk.Frame(dialog, style="Card.TFrame")
        btn.pack(fill="x", padx=14, pady=(8, 12))
        ttk.Button(btn, text="确定", style="Accent.TButton", command=confirm).pack(side="right")
        ttk.Button(btn, text="取消", command=dialog.destroy).pack(side="right", padx=(0, 8))
        lb.bind("<Double-1>", lambda _e: confirm())

    def _refresh_target_list(self) -> None:
        selection = self.target_list.curselection()
        self.target_list.delete(0, "end")
        for path in self.targets:
            tags: list[str] = []
            if path in self.subtitles:
                tags.append("字幕")
            else:
                subs = (self.media_probes.get(path) or {}).get("subtitles") or []
                if any(s.get("is_text") for s in subs):
                    tags.append("内封字幕")
            aud_streams = (self.media_probes.get(path) or {}).get("audio") or []
            if path in self.audio_tracks:
                tags.append(f"音轨#{self.audio_tracks[path]}")
            elif len(aud_streams) > 1:
                tags.append(f"{len(aud_streams)}音轨")
            prefix = f"[{'/'.join(tags)}] " if tags else ""
            self.target_list.insert("end", prefix + Path(path).name)
        for index in selection:
            if index < len(self.targets):
                self.target_list.selection_set(index)
        self._refresh_subtitle_status()

    def _refresh_subtitle_status(self) -> None:
        selection = self.target_list.curselection()
        if len(selection) != 1:
            self.subtitle_status_var.set(f"字幕：手动绑定 {len(self.subtitles)}/{len(self.targets)}（未绑定时自动发现同名/内封）")
            return
        target = self.targets[selection[0]]
        path = self.subtitles.get(target)
        if path:
            name = Path(path).name
        else:
            subs = [s for s in ((self.media_probes.get(target) or {}).get("subtitles") or ()) if s.get("is_text")]
            name = f"将自动提取内封字幕 ({len(subs)} 路)" if subs else "未手动绑定（自动发现同名）"
        track_note = f"  |  音轨 #{self.audio_tracks[target]}" if target in self.audio_tracks else ""
        self.subtitle_status_var.set("字幕：" + (name if len(name) <= 28 else name[:12] + "…" + name[-12:]) + track_note)

    def _bind_subtitle(self) -> None:
        selection = self.target_list.curselection()
        if len(selection) != 1:
            messagebox.showinfo("选择目标文件", "请先选中一个待提取文件，再绑定对应字幕。")
            return
        target = self.targets[selection[0]]
        selected = filedialog.askopenfilename(
            title=f"绑定字幕：{Path(target).name}",
            initialfile=Path(self.subtitles[target]).name if target in self.subtitles else "",
            filetypes=(("字幕文件", "*.ass *.ssa *.srt *.vtt"),),
        )
        if selected:
            self.subtitles[target] = str(Path(selected).resolve())
            self._refresh_target_list()

    def _remove_subtitles(self) -> None:
        for index in self.target_list.curselection():
            self.subtitles.pop(self.targets[index], None)
        self._refresh_target_list()

    def _remove_targets(self) -> None:
        for index in self.target_list.curselection():
            target = self.targets[index]
            self.subtitles.pop(target, None)
            self.audio_tracks.pop(target, None)
            self.media_probes.pop(target, None)
        self._remove_selected(self.target_list, self.targets)
        self._refresh_target_list()
        self._refresh_counts()

    def _clear_targets(self) -> None:
        self.subtitles.clear()
        self.audio_tracks.clear()
        self.media_probes.clear()
        self._clear_paths(self.target_list, self.targets)
        self._refresh_subtitle_status()
        self._refresh_counts()

    @staticmethod
    def _remove_selected(listbox: tk.Listbox, values: list[str]) -> None:
        for index in reversed(listbox.curselection()):
            listbox.delete(index)
            del values[index]

    @staticmethod
    def _clear_paths(listbox: tk.Listbox, values: list[str]) -> None:
        listbox.delete(0, "end")
        values.clear()

    def _add_negative_role(self) -> None:
        self.negative_roles.append([])
        self.role_list.insert("end", f"排除人物 {len(self.negative_roles)}")
        self.role_list.selection_clear(0, "end")
        self.role_list.selection_set(len(self.negative_roles) - 1)
        self._refresh_role_files()

    def _selected_role_index(self) -> int | None:
        selection = self.role_list.curselection()
        return int(selection[0]) if selection else None

    def _delete_negative_role(self) -> None:
        index = self._selected_role_index()
        if index is None:
            return
        del self.negative_roles[index]
        self.role_list.delete(0, "end")
        for row in range(len(self.negative_roles)):
            self.role_list.insert("end", f"排除人物 {row + 1}")
        if self.negative_roles:
            next_index = min(index, len(self.negative_roles) - 1)
            self.role_list.selection_set(next_index)
            self.role_list.activate(next_index)
        self._refresh_role_files()

    def _add_negative_files(self) -> None:
        index = self._selected_role_index()
        if index is None:
            self._add_negative_role()
            index = self._selected_role_index()
        if index is None:
            return
        selected = filedialog.askopenfilenames(filetypes=AUDIO_TYPES)
        for path in selected:
            normal = str(Path(path).resolve())
            if normal not in self.negative_roles[index]:
                self.negative_roles[index].append(normal)
        self._refresh_role_files()

    def _remove_negative_files(self) -> None:
        index = self._selected_role_index()
        if index is None:
            return
        for file_index in reversed(self.role_file_list.curselection()):
            del self.negative_roles[index][file_index]
        self._refresh_role_files()

    def _refresh_role_files(self) -> None:
        self.role_file_list.delete(0, "end")
        index = self._selected_role_index()
        if index is None or index >= len(self.negative_roles):
            return
        for path in self.negative_roles[index]:
            self.role_file_list.insert("end", Path(path).name)

    def _validate_job(self) -> dict[str, object] | None:
        self._commit_role_name()
        if not self.targets:
            messagebox.showwarning("缺少目标文件", "请至少添加一个待提取音频或视频。")
            return None
        try:
            threshold = float(self.threshold_var.get())
            silence_min = float(self.silence_min_var.get())
            silence_max = float(self.silence_max_var.get())
        except (TypeError, ValueError, tk.TclError):
            messagebox.showerror("设置错误", "声纹阈值和静音范围必须是有效数字。")
            return None
        if not 0.50 <= threshold <= 0.90:
            messagebox.showerror("设置错误", "声纹阈值应在 0.50 到 0.90 之间。")
            return None
        if silence_min < 0 or silence_max < silence_min:
            messagebox.showerror("设置错误", "静音下限不能大于静音上限。")
            return None
        if self.cluster_bootstrap_var.get() and self.all_sentences_var.get():
            messagebox.showerror("选项冲突", "“单集自适应扩充参考”与“输出全部单句”不能同时开启。")
            return None
        output_root = self._current_output_root()
        try:
            output_root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            messagebox.showerror("保存位置不可用", str(exc))
            return None
        output_root = output_root.resolve()
        self.output_root_var.set(str(output_root))
        self.review_tab.set_base_output_dir(output_root)
        active_roles = [
            {
                "name": str(role.get("name") or f"角色 {idx}").strip() or f"角色 {idx}",
                "references": list(role.get("references") or ()),
            }
            for idx, role in enumerate(self.target_roles, start=1)
            if role.get("references")
        ]
        export_all_speakers = bool(self.export_all_speakers_var.get() or not active_roles)
        return {
            "references": list(active_roles[0]["references"]) if active_roles else [],
            "target_roles": active_roles,
            "export_all_speakers": export_all_speakers,
            "targets": list(self.targets),
            "subtitles": dict(self.subtitles),
            "audio_tracks": dict(self.audio_tracks),
            "negative_groups": [list(group) for group in self.negative_roles if group],
            "output_root": str(output_root),
            "options": {
                "speaker_threshold": threshold,
                "silence_min_seconds": silence_min,
                "silence_max_seconds": silence_max,
                "use_overlap_detector": bool(self.overlap_var.get()),
                "use_singing_detector": bool(self.singing_var.get()),
                "branch_validation": bool(self.branch_validation_var.get()),
                "export_all_sentences": bool(self.all_sentences_var.get()),
                "export_video_clips": bool(self.video_segments_var.get()),
                "export_sample_rate": int(self.export_rate_var.get()),
                "cluster_bootstrap": bool(self.cluster_bootstrap_var.get()),
                "normalize_lufs": bool(self.normalize_lufs_var.get()),
                "cleanup_work": bool(self.cleanup_work_var.get()),
                "cluster_identity_mode": "enforce",
            },
        }

    def _launch_worker_request(self, request: dict[str, object], *, clear_results: bool = True) -> None:
        assert self.context is not None
        self.job_log_path = self.context.layout.logs / (
            f"job_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.log"
        )
        if clear_results:
            self.last_result = {}
            self.result_tree.delete(*self.result_tree.get_children())
            self.kpi_accepted.set("0")
            self.kpi_duration.set("0.0s")
            self.kpi_rejected.set("0")
            self.kpi_elapsed.set("0s")
            self.goto_review_button.configure(state="disabled")

        self.context.layout.requests.mkdir(parents=True, exist_ok=True)
        request_path = (
            self.context.layout.requests / f"request_{int(time.time())}_{uuid.uuid4().hex[:8]}.json"
        )
        request_path.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
        env = self.context.backend_environment(Path(str(request["output_root"])))
        command = [
            str(self.context.python),
            "-u",
            str(self.context.source_root / "desktop_worker.py"),
            str(request_path),
        ]
        try:
            self.worker_process = subprocess.Popen(
                command,
                cwd=str(self.context.source_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP,
            )
            _bind_kill_on_close_job(self.worker_process)
        except OSError as exc:
            messagebox.showerror("无法启动任务", str(exc))
            return
        self.running_job = True
        self._job_started_at = time.monotonic()
        self.run_button.configure(state="disabled")
        self.resume_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.job_progress.configure(value=0)
        self.main_status_var.set("任务已启动，正在初始化提取引擎……")
        self._append_job_log("开始双路语音提取任务……")

        def reader() -> None:
            assert self.worker_process is not None
            assert self.worker_process.stdout is not None
            for line in self.worker_process.stdout:
                value = line.strip()
                if not value:
                    continue
                try:
                    event = json.loads(value)
                except ValueError:
                    self.events.put(("job_log", value))
                else:
                    self.events.put(("job_event", event))
            code = self.worker_process.wait()
            try:
                request_path.unlink(missing_ok=True)
            except OSError:
                pass
            self.events.put(("job_exit", code))

        threading.Thread(target=reader, name="desktop-job-reader", daemon=True).start()

    def _start_job(self) -> None:
        if self.running_job or self.context is None:
            return
        if self.review_tab.export_busy or self.review_tab.corpus_tools.busy or self.review_tab.speaker_busy:
            messagebox.showinfo("操作冲突", "请先等待当前导出或批次合并任务完成。")
            return
        request = self._validate_job()
        if request is None:
            return
        self._launch_worker_request(request, clear_results=True)

    def _resume_incomplete_batch(self) -> None:
        if self.running_job or self.context is None:
            return
        output_root = self._current_output_root()
        candidates: list[tuple[float, Path, dict]] = []
        if output_root.is_dir():
            for state_file in output_root.glob("*/batch_state.json"):
                try:
                    data = json.loads(state_file.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("status") != "completed" and data.get("targets"):
                        candidates.append((state_file.stat().st_mtime, state_file.parent, data))
                except (OSError, ValueError):
                    continue
        if not candidates:
            messagebox.showinfo("没有可继续的批次", f"在 {output_root} 中未找到未完成的多集断点记录。")
            return
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, batch_dir, state = candidates[0]
        done = len(state.get("completed_indexes") or ())
        total = int(state.get("target_count") or len(state.get("targets") or ()))
        if not messagebox.askyesno(
            "继续未完成批次",
            f"发现未完成批次 {batch_dir.name}（已完成 {done}/{total} 集）。\n确定从第 {done + 1} 集断点继续提取吗？",
        ):
            return
        request = {
            "references": state.get("references", []),
            "target_roles": state.get("target_roles", []),
            "export_all_speakers": bool(state.get("export_all_speakers", False)),
            "targets": state.get("targets", []),
            "subtitles": state.get("subtitles", {}),
            "audio_tracks": state.get("audio_tracks", {}),
            "negative_groups": state.get("negative_groups", []),
            "output_root": str(output_root.resolve()),
            "options": state.get("options", {}),
            "resume_batch_dir": str(batch_dir),
        }
        self._launch_worker_request(request, clear_results=True)

    def _cancel_job(self) -> None:
        process = self.worker_process
        if process is None or process.poll() is not None:
            return
        if not messagebox.askyesno("中止任务", "确定要停止当前提取任务吗？"):
            return
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                creationflags=CREATE_NO_WINDOW,
                check=False,
                capture_output=True,
            )
        except OSError:
            process.terminate()
        self.main_status_var.set("正在停止任务……")

    def _handle_job_event(self, event: dict[str, object]) -> None:
        event_type = event.get("type")
        if event_type == "progress":
            value = float(event.get("value", 0.0))
            message = str(event.get("message", "正在处理"))
            self.job_progress.configure(value=value * 100)
            self.main_status_var.set(f"{value * 100:.1f}%  ·  {message}")
            self._append_job_log(f"[{value * 100:5.1f}%] {message}")
        elif event_type == "episode_complete":
            self.last_result = {"output_dir": event.get("output_dir", "")}
            for row in event.get("rows", []):
                if not isinstance(row, dict):
                    continue
                dur = float(row.get("duration", 0.0))
                spk = str(row.get("speaker_label") or "").strip()
                tgt = str(row.get("target", ""))
                disp_target = f"[{spk}] {tgt}" if spk else tgt
                self.result_tree.insert(
                    "",
                    "end",
                    values=(
                        disp_target,
                        row.get("text", ""),
                        row.get("language", ""),
                        f"{dur:.2f}s",
                        f"{float(row.get('speaker_score', 0.0)):.3f}",
                    ),
                    tags=(str(row.get("audio_file", "")),),
                )
            cur_acc = int(self.kpi_accepted.get() or 0) + int(event.get("accepted_count", 0))
            cur_rej = int(self.kpi_rejected.get() or 0) + int(event.get("rejected_count", 0))
            cur_dur = float((self.kpi_duration.get() or "0").rstrip("s") or 0.0) + sum(
                float(r.get("duration", 0.0)) for r in (event.get("rows") or ()) if isinstance(r, dict)
            )
            self.kpi_accepted.set(str(cur_acc))
            self.kpi_duration.set(f"{cur_dur:.1f}s")
            self.kpi_rejected.set(str(cur_rej))
            self.goto_review_button.configure(state="normal")
            self._append_job_log(
                f"已完成 {event.get('episode_index')}/{event.get('target_count')} "
                f"[{event.get('target')}]: 保留 {event.get('accepted_count')} 句"
            )
            self.review_tab.refresh_batches()
        elif event_type == "complete":
            self.last_result = event
            self.result_tree.delete(*self.result_tree.get_children())
            total_dur = 0.0
            for row in event.get("rows", []):
                if not isinstance(row, dict):
                    continue
                dur = float(row.get("duration", 0.0))
                total_dur += dur
                spk = str(row.get("speaker_label") or "").strip()
                tgt = str(row.get("target", ""))
                disp_target = f"[{spk}] {tgt}" if spk else tgt
                self.result_tree.insert(
                    "",
                    "end",
                    values=(
                        disp_target,
                        row.get("text", ""),
                        row.get("language", ""),
                        f"{dur:.2f}s",
                        f"{float(row.get('speaker_score', 0.0)):.3f}",
                    ),
                    tags=(str(row.get("audio_file", "")),),
                )
            accepted = int(event.get("accepted_count", 0))
            rejected = int(event.get("rejected_count", 0))
            self.kpi_accepted.set(str(accepted))
            self.kpi_duration.set(f"{total_dur:.1f}s")
            self.kpi_rejected.set(str(rejected))
            self.job_progress.configure(value=100)
            self.main_status_var.set(f"提取完成：保留 {accepted} 句（{total_dur:.1f}s），舍弃/其余 {rejected} 句")
            self._append_job_log(f"批次完成：{event.get('output_dir', '')}")
            self.goto_review_button.configure(state="normal")
            self.review_tab.refresh_batches()
        elif event_type == "error":
            message = str(event.get("message", "未知错误"))
            trace = str(event.get("traceback", ""))
            self.main_status_var.set("任务失败")
            self._append_job_log(message)
            if trace:
                self._append_job_log(trace)
            messagebox.showerror("提取失败", message)

    def _finish_job(self, return_code: int) -> None:
        if not self.running_job:
            return
        self.running_job = False
        self.run_button.configure(state="normal")
        self.resume_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        if self._job_started_at > 0:
            self.kpi_elapsed.set(self._format_elapsed(time.monotonic() - self._job_started_at))
        if return_code and not self.last_result:
            self.main_status_var.set(f"任务已停止或失败（退出代码 {return_code}）")
        self.worker_process = None

    @staticmethod
    def _format_elapsed(seconds: float) -> str:
        secs = max(0, int(seconds))
        if secs < 60:
            return f"{secs}s"
        mins, rem = divmod(secs, 60)
        return f"{mins}m {rem:02d}s"

    def _open_path(self, value: object, select: bool = False) -> None:
        if not value:
            return
        path = Path(str(value))
        try:
            if select and path.is_file():
                subprocess.Popen(["explorer", "/select,", str(path)])
            elif path.exists():
                os.startfile(str(path))
        except OSError as exc:
            messagebox.showerror("无法打开", str(exc))

    def _open_output_root(self) -> None:
        self._open_path(self._current_output_root())

    def _open_selected_result(self, _event=None) -> None:
        selected = self.result_tree.selection()
        if not selected:
            return
        tags = self.result_tree.item(selected[0], "tags")
        if tags:
            self._open_path(tags[0])

    def _format_scan_summary(self, result: dict[str, object]) -> str:
        runtime = result.get("runtime")
        any_python = result.get("any_python")
        if isinstance(runtime, dict):
            device_names = runtime.get("devices") or []
            device = "、".join(str(value) for value in device_names) or "CUDA 不可用"
            python_line = (
                f"Python：{runtime.get('version', '?')}  |  "
                f"PyTorch {runtime.get('torch_version', '?')}  |  "
                f"CUDA {runtime.get('cuda_build') or '不可用'}  |  {device}"
            )
        elif any_python:
            python_line = f"Python：已找到 {any_python}，但 CUDA/PyTorch 组合未就绪"
        else:
            python_line = "Python：未找到，将由用户确认后自动安装官方 Python 3.9.13"

        nvidia = result.get("nvidia") if isinstance(result.get("nvidia"), dict) else {}
        if nvidia.get("driver_available"):
            gpu_names = "、".join(str(value) for value in nvidia.get("gpus", []))
            driver_line = f"NVIDIA：{gpu_names}（驱动 {nvidia.get('driver_version', '?')}）"
        else:
            driver_line = "NVIDIA：未检测到可用驱动或显卡"

        missing = result.get("missing", [])
        found_models = len(result.get("assets", {}))
        model_line = f"模型：已找到 {found_models}/{found_models + len(missing)}"
        if missing:
            model_line += "；缺失 " + "、".join(getattr(item, "label", str(item)) for item in missing)

        missing_modules = result.get("missing_modules", [])
        module_line = (
            "Python 依赖：全部可用"
            if not missing_modules
            else "Python 依赖缺失：" + "、".join(str(value) for value in missing_modules)
        )
        tools = result.get("tools") if isinstance(result.get("tools"), dict) else {}
        missing_tools = tools.get("missing", []) if tools else []
        tool_line = (
            "媒体与后端：全部可用"
            if not missing_tools
            else "媒体与后端缺失：" + "、".join(str(value) for value in missing_tools)
        )
        download_mb = int(result.get("missing_mb", 0))
        download_line = (
            "无需下载模型或 Python。"
            if download_mb == 0
            else f"预计缺失下载量约 {download_mb / 1024:.2f} GB（已有资源不会重复下载）。"
        )
        return "\n".join((python_line, driver_line, module_line, model_line, tool_line, download_line))

    def _log_scan_result(self, result: dict[str, object]) -> None:
        self._append_setup_log("—— 完整扫描报告 ——")
        for state in result.get("python_states", []):
            if not isinstance(state, dict):
                continue
            candidate = state.get("candidate") or state.get("executable")
            if not state.get("runnable"):
                self._append_setup_log(f"[Python 不可用] {candidate}")
                continue
            self._append_setup_log(
                f"[Python] {candidate} | {state.get('version', '?')} | "
                f"torch={'是' if state.get('torch') else '否'} | CUDA={'是' if state.get('cuda_available') else '否'}"
            )
        for row in result.get("component_rows", []):
            if not isinstance(row, dict):
                continue
            if row.get("ready"):
                self._append_setup_log(f"[模型可用] {row.get('label')}：{row.get('path')}")
            else:
                self._append_setup_log(f"[模型缺失] {row.get('label')}（约 {row.get('download_mb', 0)} MB）")
        tools = result.get("tools") if isinstance(result.get("tools"), dict) else {}
        for label, path in tools.get("rows", {}).items():
            self._append_setup_log(f"[{'可用' if path else '缺失'}] {label}" + (f"：{path}" if path else ""))
        self._append_setup_log("—— 扫描完成 ——")

    def _poll_events(self) -> None:
        if self.running_job and self._job_started_at > 0:
            self.kpi_elapsed.set(self._format_elapsed(time.monotonic() - self._job_started_at))
        try:
            while True:
                event_type, payload = self.events.get_nowait()
                if event_type == "scan_progress":
                    value, message = payload
                    self.setup_progress.configure(value=float(value) * 100)
                    self.setup_status_var.set(str(message))
                    self._append_setup_log(str(message))
                elif event_type == "scan_complete":
                    self.scan_running = False
                    self.rescan_button.configure(state="normal")
                    result = payload if isinstance(payload, dict) else {}
                    self.last_scan_result = result
                    python = result.get("python") or result.get("any_python")
                    self.python_var.set(str(python) if python else "未找到 Python")
                    self.setup_summary_var.set(self._format_scan_summary(result))
                    self.setup_progress.configure(value=100)
                    self._log_scan_result(result)
                    if result.get("python_install_required"):
                        self.setup_status_var.set("扫描完成：请安装 Python")
                        self.install_button.configure(text="自动安装 Python", state="normal")
                        self.runtime_help_button.configure(state="normal")
                        self.root.after(150, self._show_runtime_requirement_dialog)
                    elif not result.get("runtime_ready"):
                        self.setup_status_var.set("扫描完成：CUDA/PyTorch 环境未就绪")
                        self.install_button.configure(text="环境未就绪", state="disabled")
                        self.runtime_help_button.configure(state="normal")
                        self.root.after(150, self._show_runtime_requirement_dialog)
                    elif result.get("ready"):
                        self.setup_status_var.set("扫描完成：全部依赖满足，正在进入主界面")
                        self.install_button.configure(text="正在进入", state="disabled")
                        self.runtime_help_button.configure(state="disabled")
                        self.root.after(50, self._start_finalize_inspection)
                    else:
                        self.setup_status_var.set("扫描完成：发现缺失依赖")
                        self.install_button.configure(text="安装缺失项", state="normal")
                        self.runtime_help_button.configure(state="disabled")
                        self.root.after(150, self._prompt_install_missing)
                elif event_type == "scan_error":
                    self.scan_running = False
                    self.rescan_button.configure(state="normal")
                    self.install_button.configure(text="等待扫描", state="disabled")
                    self.setup_status_var.set("扫描失败")
                    self._append_setup_log(str(payload))
                elif event_type == "boot_progress":
                    value, message = payload
                    self.setup_progress.configure(value=float(value) * 100)
                    self.setup_status_var.set(str(message))
                    self._append_setup_log(str(message))
                elif event_type == "boot_complete":
                    self.boot_running = False
                    self._show_main(payload)
                elif event_type == "python_install_complete":
                    self.boot_running = False
                    self.python_var.set(str(payload))
                    self.setup_status_var.set("Python 安装完成，正在重新完整扫描……")
                    self._append_setup_log(f"Python 安装完成：{payload}")
                    self.root.after(100, self._start_scan)
                elif event_type == "boot_error":
                    self.boot_running = False
                    self.rescan_button.configure(state="normal")
                    if getattr(sys, "frozen", False):
                        self.install_button.configure(text="重试安装", state="normal")
                    elif self.last_scan_result.get("ready"):
                        self.install_button.configure(text="重试进入", state="normal")
                    elif self.last_scan_result.get("python_install_required"):
                        self.install_button.configure(text="自动安装 Python", state="normal")
                    elif self.last_scan_result.get("runtime_ready"):
                        self.install_button.configure(text="安装缺失项", state="normal")
                    else:
                        self.install_button.configure(text="环境未就绪", state="disabled")
                        self.runtime_help_button.configure(state="normal")
                    self.setup_status_var.set("安装或检查失败")
                    self._append_setup_log(str(payload))
                    messagebox.showerror("安装失败", str(payload))
                elif event_type == "job_event":
                    if isinstance(payload, dict):
                        self._handle_job_event(payload)
                elif event_type == "job_log":
                    self._append_job_log(str(payload))
                elif event_type == "job_exit":
                    self._finish_job(int(payload))
                elif event_type == "bg_update_found":
                    if isinstance(payload, UpdatePlan) and payload.has_update:
                        self._cached_update_plan = payload
                        self.update_button.configure(
                            text=f"⬆️ 可更新 v{payload.remote_version}",
                            style="Accent.TButton",
                        )
                        if not self.running_job:
                            self.main_status_var.set(
                                f"发现新版本 v{payload.remote_version}（增量包 {format_bytes(payload.download_bytes)}），点击右上角即可更新"
                            )
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _on_close(self) -> None:
        if self.closing:
            return
        if self.review_tab.export_busy or self.review_tab.corpus_tools.busy or self.review_tab.speaker_busy:
            messagebox.showinfo("正在处理", "数据集导出或角色探索尚未完成，请稍后再关闭窗口。", parent=self.root)
            return
        if self.scan_running or self.boot_running:
            if not messagebox.askyesno("退出确认", "环境检测或组件安装正在进行中，确定中止并退出吗？", parent=self.root):
                return
        if self.running_job:
            if not messagebox.askyesno("退出确认", "提取任务仍在运行，确定中止任务并退出吗？"):
                return
            process = self.worker_process
            if process and process.poll() is None:
                try:
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        creationflags=CREATE_NO_WINDOW,
                        check=False,
                        capture_output=True,
                    )
                except OSError:
                    process.terminate()
        self.closing = True
        self.review_tab.flush_pending_save()
        self.review_tab.cleanup_temp_files()
        self.root.destroy()


def _record_crash(exc_text: str) -> Path | None:
    try:
        base = (
            Path(sys.executable).resolve().parent
            if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parent.parent
        )
        log_dir = base / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        crash_path = log_dir / "desktop_crash.log"
        with crash_path.open("a", encoding="utf-8") as handle:
            handle.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]\n{exc_text}\n")
        return crash_path
    except OSError:
        return None


def main() -> int:
    import traceback

    try:
        enable_windows_dpi_awareness()
        if getattr(sys, "frozen", False):
            from launcher.portable_resources import initialize_portable_process

            install_root = Path(sys.executable).resolve().parent
            initialize_portable_process(install_root)
            os.environ["VOICE_EXTRACT_WAVLM_MODEL"] = str(install_root / "resource/model/speaker/wavlm-base-plus-sv")
        root = tk.Tk()

        def _tk_excepthook(exc_type, exc_value, exc_tb) -> None:
            detail = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            _record_crash(detail)
            try:
                messagebox.showerror("界面异常", f"{exc_value}")
            except Exception:
                pass

        root.report_callback_exception = _tk_excepthook
        VoiceExtractorDesktop(root)
        root.mainloop()
        return 0
    except BaseException:
        detail = traceback.format_exc()
        crash_file = _record_crash(detail)
        try:
            err_root = tk.Tk()
            err_root.withdraw()
            hint = f"\n\n详细日志：{crash_file}" if crash_file else ""
            messagebox.showerror("启动失败", f"Voice Extractor 启动时发生错误：\n{detail.splitlines()[-1]}{hint}")
            err_root.destroy()
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
