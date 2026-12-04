"""Studio-grade Desktop review, waveform audition/trimming and dataset export tab."""
from __future__ import annotations

import copy
import json
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from launcher.desktop_settings import load_settings
from launcher.desktop_theme import COLORS, FONT_MONO, FONT_UI, apply_dark_titlebar, scaled
from launcher.desktop_widgets import DecisionCardButton, ScrollableForm, WaveformCanvas
from launcher.review_store import read_review, review_path, write_review
from launcher.training_material import (
    discover_batch_speakers,
    export_batch_seeds,
    high_confidence_borderline,
    information_rank,
    partial_intervals,
    partial_keep_segments,
    review_rank,
    reviewable,
    validated_rows,
)

try:
    import winsound

    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False


LABEL_MAP = {
    "correct": "✔ 目标",
    "wrong": "✖ 非目标",
    "partial": "✂ 部分",
    "singing": "♫ 歌声",
    "overlap": "👥 重叠",
    "skip": "⊘ 跳过",
}

PROVENANCE_LABELS = {
    "track1_acoustic": "纯声学路",
    "track2_subtitle": "字幕第二路",
    "dual_track_merged": "双路合流",
}


def _is_link_or_junction(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        isjunction = getattr(os.path, "isjunction", None)
        return bool(isjunction and isjunction(path))
    except OSError:
        return True


def _has_unsafe_link_under(base: Path, relative: str) -> bool:
    cur = base
    for part in Path(relative).parts:
        if part in ("", "."):
            continue
        if part == "..":
            return True
        cur = cur / part
        if _is_link_or_junction(cur):
            return True
    return False


def _normalize_rel_path(value: object) -> str:
    text = str(value or "").replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    return text


class DesktopReviewTab:
    """批次音频波形试听、快捷标注、拖拽去污染与数据集导出。"""

    def __init__(
        self,
        parent_notebook: ttk.Notebook,
        root: tk.Tk,
        base_output_dir: Path,
        set_references=None,
    ) -> None:
        self.root = root
        self.notebook = parent_notebook
        self.base_output_dir = Path(base_output_dir)
        self.set_references = set_references
        self.playing_until = 0.0
        self.speaker_events: queue.Queue = queue.Queue()
        self.speaker_busy = False
        self._temp_playback_files: set[Path] = set()
        self._active_keep_temp: Path | None = None
        self._active_play_temp: Path | None = None
        self._transcript_save_after: str | None = None
        self._undo_stack: list[tuple[list[tuple[str, dict | None]], int]] = []

        prefs = load_settings()
        self.tab_frame = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.tab_frame, text="  🎧 试听与导出  ")

        self.batches: list[Path] = []
        self.current_batch_path: Path | None = None
        self.segments: list[dict] = []
        self.current_index: int = -1
        self.reviews: dict[str, dict] = {}
        self.filter_var = tk.StringVar(value="全部可审片段")
        self.speaker_filter_var = tk.StringVar(value="全部人物")
        self._speaker_display_to_label: dict[str, str] = {"全部人物": ""}
        self._speaker_labels: list[str] = []
        self.search_var = tk.StringVar(value="")
        self.speed_var = tk.StringVar(value="1.0x")
        self.boundary_label_var = tk.StringVar(value="边界: ±0.00s")
        self.gpt_list_var = tk.BooleanVar(value=True)
        self.export_format_var = tk.StringVar(value="标准 / GPT-SoVITS")
        self.output_mode_var = tk.StringVar(value="ZIP 压缩包")
        self.condition_duration_var = tk.BooleanVar(value=False)
        self.quality_var = tk.StringVar(value="全部质量")
        self.blind_mode_var = tk.BooleanVar(value=bool(prefs.get("blind_mode", True)))
        self.auto_next_var = tk.BooleanVar(value=bool(prefs.get("auto_next_on_rate", True)))
        self.current_status_var = tk.StringVar(value="请选择一个输出批次开始试听")
        self.cluster_summary_var = tk.StringVar(value="簇分析：未载入")
        self.current_audio_file: Path | None = None
        self.manifest: dict = {}
        self.export_busy = False
        self.export_events: queue.Queue = queue.Queue()
        self._decision_buttons: dict[str, DecisionCardButton] = {}
        self._review_sash_initialized = False

        self._build_ui()
        self._bind_review_keys(self.tab_frame)
        self.root.bind("<KeyPress>", self._on_key, add="+")
        self.notebook.bind(
            "<<NotebookTabChanged>>",
            self._on_tab_changed,
            add="+",
        )
        self.refresh_batches(auto_load=False)
        self.root.after(250, self._poll_export)

    def _on_tab_changed(self, _event=None) -> None:
        if self.notebook.select() != str(self.tab_frame):
            self.stop_playback()
        elif self.current_batch_path is None and self.batches:
            self._on_batch_selected()

    def set_base_output_dir(self, path: Path) -> None:
        resolved = Path(path)
        if resolved != self.base_output_dir:
            self.base_output_dir = resolved
            self.refresh_batches(auto_load=self.notebook.select() == str(self.tab_frame))

    def select_batch_dir(self, batch_dir: Path) -> None:
        self.flush_pending_save()
        target = Path(batch_dir)
        if target.parent.is_dir() and target.parent != self.base_output_dir:
            self.base_output_dir = target.parent
        self.refresh_batches()
        for batch in self.batches:
            if batch.name == target.name:
                self.batch_combo.set(batch.name)
                self.current_batch_path = batch
                self.load_current_batch()
                return

    def apply_preferences(self, prefs: dict[str, object]) -> None:
        self.blind_mode_var.set(bool(prefs.get("blind_mode", True)))
        self.auto_next_var.set(bool(prefs.get("auto_next_on_rate", True)))
        if self.current_index >= 0:
            self._refresh_diagnostics_panel()

    def _build_ui(self) -> None:
        c = COLORS
        paned = ttk.Panedwindow(self.tab_frame, orient="horizontal")
        paned.pack(fill="both", expand=True)

        # ── Left: Batch & Segment List ──
        left_card = ttk.Frame(paned, style="Card.TFrame", padding=12)
        left_card.columnconfigure(0, weight=1)
        left_card.rowconfigure(5, weight=1)

        batch_header = ttk.Frame(left_card, style="Card.TFrame")
        batch_header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        ttk.Label(batch_header, text="输出批次", style="CardTitle.TLabel").pack(side="left")
        ttk.Button(batch_header, text="刷新", width=6, command=self.refresh_batches).pack(side="right")

        self.batch_combo = ttk.Combobox(left_card, state="readonly", width=34)
        self.batch_combo.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        self.batch_combo.bind("<<ComboboxSelected>>", self._on_batch_selected)

        filter_row = ttk.Frame(left_card, style="Card.TFrame")
        filter_row.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self.filter_combo = ttk.Combobox(
            filter_row,
            state="readonly",
            textvariable=self.filter_var,
            values=("全部可审片段", "高信息量", "未审", "已标目标", "部分混入", "Gold", "Silver", "Review"),
            width=14,
        )
        self.filter_combo.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.filter_combo.bind("<<ComboboxSelected>>", lambda _e: self._render_tree())
        self.search_entry = ttk.Entry(filter_row, textvariable=self.search_var, width=14)
        self.search_entry.pack(side="right", fill="x", expand=True)
        self.search_entry.bind("<KeyRelease>", lambda _e: self._render_tree())

        quick_row = ttk.Frame(left_card, style="Card.TFrame")
        quick_row.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Button(quick_row, text="一键信任主输出", command=self.trust_main_output).pack(side="left")
        ttk.Button(quick_row, text="撤销 [Ctrl+Z]", command=self.undo_last_action).pack(side="left", padx=(6, 0))
        self.borderline_button = ttk.Button(quick_row, text="采纳高分候选", command=self.trust_borderline)

        progress_row = ttk.Frame(left_card, style="Card.TFrame")
        progress_row.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        progress_row.columnconfigure(0, weight=1)
        self.progress_label = ttk.Label(progress_row, text="进度：0 / 0 已审", style="CardText.TLabel")
        self.progress_label.grid(row=0, column=0, sticky="w")
        self.review_progress = ttk.Progressbar(progress_row, maximum=100)
        self.review_progress.grid(row=1, column=0, sticky="ew", pady=(4, 0))

        columns = ("ordinal", "status", "duration", "text")
        self.tree = ttk.Treeview(left_card, columns=columns, show="headings", height=20)
        self.tree.heading("ordinal", text="#")
        self.tree.heading("status", text="标注")
        self.tree.heading("duration", text="时长")
        self.tree.heading("text", text="识别文本")
        self.tree.column("ordinal", width=scaled(self.root, 44), anchor="center", stretch=False)
        self.tree.column("status", width=scaled(self.root, 84), anchor="center", stretch=False)
        self.tree.column("duration", width=scaled(self.root, 60), anchor="center", stretch=False)
        self.tree.column("text", width=scaled(self.root, 210), anchor="w")

        tree_scroll = ttk.Scrollbar(left_card, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)
        self.tree.grid(row=5, column=0, sticky="nsew")
        tree_scroll.grid(row=5, column=1, sticky="ns")
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        # ── Right: Studio Waveform, Audition, Decision & Export ──
        self.review_form = ScrollableForm(paned, padding=16)
        right_card = self.review_form.body
        right_card.columnconfigure(0, weight=1)

        paned.add(left_card, weight=3)
        paned.add(self.review_form, weight=5)

        def init_sash(event):
            if not self._review_sash_initialized and event.width > 500:
                self._review_sash_initialized = True
                paned.sashpos(0, max(scaled(self.root, 360), round(event.width * 0.36)))

        paned.bind("<Configure>", init_sash)

        # Top toolbar + cluster summary
        top_bar = ttk.Frame(right_card, style="Card.TFrame")
        top_bar.pack(fill="x", pady=(0, 8))
        ttk.Button(top_bar, text="🔍 角色簇探索 / 导出参考种子", command=self.open_speakers).pack(side="left")
        from launcher.desktop_corpus import DesktopCorpusTools

        self.corpus_tools = DesktopCorpusTools(self, top_bar)

        toggles = ttk.Frame(top_bar, style="Card.TFrame")
        toggles.pack(side="right")
        ttk.Checkbutton(
            toggles, text="盲听模式", variable=self.blind_mode_var, command=self._on_blind_toggle
        ).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(toggles, text="标注后自动下一句", variable=self.auto_next_var).pack(side="left")

        self.speaker_bar = ttk.Frame(right_card, style="Card.TFrame")
        ttk.Label(self.speaker_bar, text="当前人物:", style="CardText.TLabel").pack(side="left", padx=(0, 6))
        self.speaker_combo = ttk.Combobox(
            self.speaker_bar,
            textvariable=self.speaker_filter_var,
            state="readonly",
            values=("全部人物",),
            width=26,
        )
        self.speaker_combo.pack(side="left")
        self.speaker_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_speaker_selected())
        ttk.Button(self.speaker_bar, text="重命名人物", command=self.rename_current_speaker).pack(side="left", padx=(8, 0))
        ttk.Button(self.speaker_bar, text="合并到…", command=self.merge_current_speaker).pack(side="left", padx=(6, 0))

        self.cluster_summary_label = ttk.Label(
            right_card, textvariable=self.cluster_summary_var, style="CardMuted.TLabel", wraplength=740
        )
        self.cluster_summary_label.pack(anchor="w", pady=(0, 8))

        # Segment title & pill badges
        title_box = ttk.Frame(right_card, style="Card.TFrame")
        title_box.pack(fill="x", pady=(0, 6))
        self.current_title_label = ttk.Label(title_box, text="未选择片段", font=(FONT_UI, 12, "bold"), background=c["surface"])
        self.current_title_label.pack(side="left", anchor="w")

        self.diag_frame = ttk.Frame(right_card, style="Card.TFrame")
        self.diag_frame.pack(fill="x", pady=(0, 8))
        self.diag_label = ttk.Label(self.diag_frame, text="", foreground=c["cyan_fg"], background=c["surface"], font=(FONT_MONO, 9))
        self.diag_label.pack(anchor="w")

        # Interactive Waveform Card
        wave_box = ttk.LabelFrame(right_card, text=" 音频波形 · 点击跳转 · 拖左右端杆可 ±0.8s 扩/剪 · 中间拖拽标混入 ", padding=10)
        wave_box.pack(fill="x", pady=(0, 10))
        self.waveform = WaveformCanvas(
            wave_box,
            on_intervals_changed=self._on_waveform_intervals,
            on_seek=self._on_waveform_seek,
            on_boundary_changed=self._on_boundary_changed,
            height=scaled(self.root, 106),
        )
        self.waveform.pack(fill="x", expand=True)

        transport = ttk.Frame(wave_box, style="Card.TFrame")
        transport.pack(fill="x", pady=(8, 0))
        left_ctrl = ttk.Frame(transport, style="Card.TFrame")
        left_ctrl.pack(side="left")
        ttk.Button(left_ctrl, text="◀ 上一句 [W]", command=self.prev_segment).pack(side="left", padx=(0, 5))
        ttk.Button(left_ctrl, text="▶ 播放 / 停止 [Space]", style="Accent.TButton", command=self.toggle_play).pack(
            side="left", padx=(0, 5)
        )
        ttk.Button(left_ctrl, text="↺ 重播 [R]", command=self.replay_current).pack(side="left", padx=(0, 5))
        ttk.Button(left_ctrl, text="下一句 [S] ▶", command=self.next_segment).pack(side="left", padx=(0, 8))
        ttk.Combobox(
            left_ctrl,
            textvariable=self.speed_var,
            state="readonly",
            values=("1.0x", "1.25x", "1.5x"),
            width=5,
        ).pack(side="left")

        right_ctrl = ttk.Frame(transport, style="Card.TFrame")
        right_ctrl.pack(side="right")
        ttk.Label(right_ctrl, textvariable=self.boundary_label_var, style="CardMuted.TLabel").pack(side="left", padx=(0, 6))
        self.reset_boundary_button = ttk.Button(
            right_ctrl, text="重置边界", command=self._reset_boundary_adjust, state="disabled"
        )
        self.reset_boundary_button.pack(side="left", padx=(0, 6))
        self.keep_play_button = ttk.Button(
            right_ctrl, text="▶ 试听保留段", command=self.play_keep_segment, state="disabled"
        )
        self.keep_play_button.pack(side="left", padx=(0, 6))
        self.clear_partial_button = ttk.Button(
            right_ctrl, text="清除标记", command=self._clear_partial_intervals, state="disabled"
        )
        self.clear_partial_button.pack(side="left")

        # STT Transcript editor
        stt_box = ttk.LabelFrame(right_card, text=" 识别文本（标为目标匹配或部分混入后可直接修订，400ms 自动防抖保存） ", padding=10)
        stt_box.pack(fill="x", pady=(0, 10))
        self.stt_var = tk.StringVar(value="")
        self.stt_display = ttk.Entry(stt_box, textvariable=self.stt_var, font=(FONT_UI, 11), state="readonly")
        self.stt_display.pack(fill="x")
        self.stt_display.bind("<KeyRelease>", self._revise_transcript)

        # Dark Studio 6-Button Decision Grid
        decision_box = ttk.LabelFrame(right_card, text=" 人工试听裁决（快捷键 1–6） ", padding=10)
        decision_box.pack(fill="x", pady=(0, 12))
        decision_box.columnconfigure((0, 1, 2), weight=1)

        specs = [
            ("correct", "✔ 目标匹配", "完全纯净，进入数据集", "1", c["emerald_bg"], c["emerald_hover"], c["emerald_fg"], c["emerald_border"]),
            ("wrong", "✖ 整句非目标", "错人或非目标角色", "2", c["rose_bg"], c["rose_hover"], c["rose_fg"], c["rose_border"]),
            ("partial", "✂ 部分混入", "拖拽波形或输入区间裁切", "3", c["amber_bg"], c["amber_hover"], c["amber_fg"], c["amber_border"]),
            ("singing", "♫ 歌声混入", "伴奏人声 / 演唱段落", "4", c["violet_bg"], c["violet_hover"], c["violet_fg"], c["violet_border"]),
            ("overlap", "👥 多人重叠", "多人同时发声无法切分", "5", c["cyan_bg"], c["cyan_hover"], c["cyan_fg"], c["cyan_border"]),
            ("skip", "⊘ 跳过待查", "暂不确定，稍后复核", "6", c["slate_bg"], c["slate_hover"], c["slate_fg"], c["slate_border"]),
        ]
        for idx, (key, title, sub, sc, bg, hover, fg, border) in enumerate(specs):
            btn = DecisionCardButton(
                decision_box,
                title=title,
                subtitle=sub,
                shortcut=sc,
                bg=bg,
                hover=hover,
                fg=fg,
                border=border,
                command=lambda k=key: self.apply_decision(k),
            )
            btn.grid(row=idx // 3, column=idx % 3, sticky="nsew", padx=5, pady=5)
            self._decision_buttons[key] = btn

        # Dataset Export Card
        export_box = ttk.LabelFrame(right_card, text=" 数据集导出（干净干声 + 文本 + GPT-SoVITS 清单） ", padding=12)
        export_box.pack(fill="x", pady=(0, 8))

        row1 = ttk.Frame(export_box, style="Card.TFrame")
        row1.pack(fill="x", pady=(0, 6))
        self.export_speaker = tk.StringVar(value="target")
        self.export_language = tk.StringVar(value="JA")
        ttk.Label(row1, text="说话人:", style="CardText.TLabel").pack(side="left")
        ttk.Entry(row1, textvariable=self.export_speaker, width=12).pack(side="left", padx=(4, 10))
        ttk.Label(row1, text="语言:", style="CardText.TLabel").pack(side="left")
        ttk.Combobox(
            row1,
            textvariable=self.export_language,
            state="readonly",
            values=("JA", "ZH", "EN", "KO", "YUE"),
            width=5,
        ).pack(side="left", padx=(4, 10))
        ttk.Label(row1, text="质量:", style="CardText.TLabel").pack(side="left")
        ttk.Combobox(
            row1, textvariable=self.quality_var, state="readonly", values=("全部质量", "Silver", "Gold"), width=9
        ).pack(side="left", padx=(4, 10))
        ttk.Label(row1, text="格式:", style="CardText.TLabel").pack(side="left")
        ttk.Combobox(
            row1,
            textvariable=self.export_format_var,
            state="readonly",
            values=("标准 / GPT-SoVITS", "CosyVoice2", "Fish-Speech", "F5-TTS", "RVC (免文本)", "含清洗SRT"),
            width=16,
        ).pack(side="left", padx=(4, 0))

        row1b = ttk.Frame(export_box, style="Card.TFrame")
        row1b.pack(fill="x", pady=(0, 8))
        ttk.Label(row1b, text="输出:", style="CardText.TLabel").pack(side="left")
        ttk.Combobox(
            row1b,
            textvariable=self.output_mode_var,
            state="readonly",
            values=("ZIP 压缩包", "文件夹直出"),
            width=11,
        ).pack(side="left", padx=(4, 12))
        ttk.Checkbutton(row1b, text="3–10s 智能切拼", variable=self.condition_duration_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(row1b, text="附带 GPT-SoVITS train.list", variable=self.gpt_list_var).pack(side="left")

        row2 = ttk.Frame(export_box, style="Card.TFrame")
        row2.pack(fill="x")
        ttk.Label(row2, textvariable=self.current_status_var, style="CardText.TLabel", wraplength=420).pack(
            side="left", anchor="w"
        )
        self.export_button = ttk.Button(
            row2, text="📦 导出数据集", style="Success.TButton", command=self.export_verified_zip
        )
        self.export_button.pack(side="right", padx=(6, 0))
        ttk.Button(row2, text="保存标注", command=self.save_review).pack(side="right", padx=(6, 0))
        ttk.Button(row2, text="打开标注目录", command=self.open_annotations).pack(side="right")

    def refresh_batches(self, auto_load: bool = True) -> None:
        if not self.base_output_dir.exists():
            self.batches = []
            self.batch_combo["values"] = ()
            return
        self.batches = [
            p
            for p in sorted(self.base_output_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
            if p.is_dir()
            and ((p / "batch_manifest.json").exists() or (p / "manifest.json").exists() or list(p.glob("*.wav")))
        ]
        items = [b.name for b in self.batches]
        self.batch_combo["values"] = items
        current_name = self.batch_combo.get()
        if items and (not current_name or current_name not in items):
            self.batch_combo.current(0)
            if auto_load:
                self._on_batch_selected()

    def _on_batch_selected(self, _event=None) -> None:
        self.flush_pending_save()
        selected_name = self.batch_combo.get()
        if not selected_name:
            return
        for b in self.batches:
            if b.name == selected_name:
                self.current_batch_path = b
                break
        self.load_current_batch()

    def load_current_batch(self) -> None:
        if not self.current_batch_path:
            return
        manifest_file = self.current_batch_path / "batch_manifest.json"
        if not manifest_file.is_file():
            manifest_file = self.current_batch_path / "manifest.json"

        manifest: dict = {}
        if manifest_file.exists():
            try:
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                manifest = {}

        self.reviews = {}
        if hasattr(self, "_undo_stack"):
            self._undo_stack.clear()
        summaries = []
        for report_file in sorted(self.current_batch_path.rglob("cluster_report.json")):
            try:
                if report_file.stat().st_size > 8 * 1024 * 1024:
                    with report_file.open("r", encoding="utf-8", errors="ignore") as rf:
                        head = rf.read(65536)
                    cc_m = re.search(r'"cluster_count"\s*:\s*(\d+)', head)
                    tc_m = re.search(r'"target_cluster_id"\s*:\s*(\d+|null)', head)
                    cc = int(cc_m.group(1)) if cc_m else 0
                    tc = tc_m.group(1) if tc_m and tc_m.group(1) != "null" else None
                    summaries.append(f"{cc} 个簇 · " + (f"目标簇 #{tc}" if tc is not None else "历史大报告已快速摘要"))
                else:
                    report = json.loads(report_file.read_text(encoding="utf-8"))
                    target = next((c for c in report.get("clusters", []) if c.get("is_target")), None)
                    summaries.append(
                        f"{report.get('cluster_count', 0)} 个簇 · "
                        + (f"目标簇 #{target['cluster_id']}（{target['member_count']} 轮）" if target else "未找到目标簇")
                    )
            except (OSError, ValueError, KeyError):
                summaries.append("簇报告无法读取")
        self.cluster_summary_var.set("；".join(summaries) or "双路提取批次（无簇摘要报告）")

        try:
            self.reviews = read_review(self.current_batch_path).get("reviews", {})
        except (OSError, ValueError) as exc:
            self.current_status_var.set(f"标注读取失败：{exc}")

        self.segments = []
        if isinstance(manifest.get("sentences"), list):
            for ordinal, row, path, _relative in reviewable(self.current_batch_path, manifest):
                diagnostics = row.get("diagnostics") or {}
                cluster_tier = diagnostics.get("cluster_tier")
                if row.get("accepted"):
                    view = "A"
                elif diagnostics.get("remaining_sentence_export"):
                    view = "remaining"
                elif cluster_tier == "B":
                    view = "B"
                else:
                    view = "removed"
                prefix = {"A": "", "B": "[⚡候选] ", "remaining": "[其余] ", "removed": "[已撤下] "}[view]
                raw_text = row.get("text") or row.get("whisper_text", "")
                spk_label = str(row.get("speaker_label") or diagnostics.get("speaker_label") or "").strip()
                spk_kind = str(row.get("speaker_kind") or diagnostics.get("speaker_kind") or "").strip()
                self.segments.append(
                    {
                        "ordinal": ordinal,
                        "file": path,
                        "filename": path.name,
                        "duration": max(0.0, float(row.get("end") or 0) - float(row.get("start") or 0)),
                        "prefix": prefix,
                        "raw_text": raw_text,
                        "stt_text": prefix + raw_text,
                        "row": row,
                        "view": view,
                        "tier": diagnostics.get("speaker_tier", ""),
                        "pathway": PROVENANCE_LABELS.get(
                            str(diagnostics.get("track_provenance") or ""),
                            "簇级判决" if diagnostics.get("cluster_identity") else "双路合流",
                        ),
                        "score": row.get("speaker_score"),
                        "speaker_label": spk_label,
                        "speaker_kind": spk_kind,
                    }
                )
        else:
            wavs = sorted(self.current_batch_path.glob("*.wav"), key=lambda p: p.name)
            for idx, wav in enumerate(wavs, start=1):
                txt_path = wav.with_suffix(".txt")
                stt = txt_path.read_text(encoding="utf-8").strip() if txt_path.exists() else ""
                duration = 0.0
                try:
                    with wave.open(str(wav), "rb") as sound:
                        duration = sound.getnframes() / sound.getframerate()
                except (OSError, EOFError, wave.Error):
                    pass
                self.segments.append(
                    {
                        "ordinal": idx,
                        "file": wav,
                        "filename": wav.name,
                        "duration": duration,
                        "prefix": "",
                        "raw_text": stt,
                        "stt_text": stt,
                        "view": "A",
                        "tier": "normal",
                        "pathway": "独立目录",
                        "score": None,
                    }
                )
            manifest = {
                "sentences": [
                    {
                        "accepted": True,
                        "audio_file": seg["filename"],
                        "start": 0.0,
                        "end": seg["duration"],
                        "text": seg["stt_text"],
                    }
                    for seg in self.segments
                ]
            }

        self.manifest = manifest
        self._refresh_speaker_controls(manifest)
        views = {self._segment_view(seg) for seg in self.segments}
        filters = ["全部可审片段", "高信息量", "未审", "已标目标", "部分混入", "Gold", "Silver", "Review"]
        if len(views) > 1 and "A" in views:
            filters.append("主输出")
        if "remaining" in views:
            filters.append("其余单句")
        if "B" in views:
            filters.append("已保存候选")
            self.borderline_button.pack(side="left", padx=(6, 0))
        else:
            self.borderline_button.pack_forget()
        if "removed" in views:
            filters.append("已撤下片段")
        self.filter_combo.configure(values=filters)
        if self.filter_var.get() not in filters:
            self.filter_var.set("全部可审片段")
        self.current_index = -1
        self._render_tree()
        if self.tree.get_children():
            self.select_segment(int(self.tree.get_children()[0]))
        else:
            self.waveform.load_audio(None)

    def _selected_speaker_label(self) -> str:
        display_map = getattr(self, "_speaker_display_to_label", None) or {}
        if hasattr(self, "speaker_filter_var"):
            return display_map.get(self.speaker_filter_var.get(), "")
        return ""

    def _refresh_speaker_controls(self, manifest: dict) -> None:
        counts: dict[str, int] = {}
        durs: dict[str, float] = {}
        for seg in self.segments:
            lbl = str(seg.get("speaker_label") or "").strip()
            if lbl:
                counts[lbl] = counts.get(lbl, 0) + 1
                durs[lbl] = durs.get(lbl, 0.0) + float(seg.get("duration") or 0.0)
        ordered: list[str] = []
        for sp in manifest.get("speakers") or ():
            if isinstance(sp, dict):
                lbl = str(sp.get("speaker_label") or "").strip()
                if lbl and lbl in counts and lbl not in ordered:
                    ordered.append(lbl)
        for lbl in counts:
            if lbl not in ordered:
                ordered.append(lbl)
        self._speaker_labels = ordered
        prev_label = self._selected_speaker_label()
        self._speaker_display_to_label = {"全部人物": ""}
        displays = ["全部人物"]
        selected_disp = "全部人物"
        for lbl in ordered:
            disp = f"{lbl} ({counts[lbl]}句 / {durs[lbl]:.1f}s)"
            self._speaker_display_to_label[disp] = lbl
            displays.append(disp)
            if prev_label and lbl == prev_label:
                selected_disp = disp
        if not hasattr(self, "speaker_combo") or not hasattr(self, "speaker_bar"):
            return
        self.speaker_combo.configure(values=displays)
        self.speaker_filter_var.set(selected_disp)
        is_multi = len(ordered) >= 2 or (
            manifest.get("mode") in {"zero_ref", "multi_target", "target_plus_all"} and bool(ordered)
        )
        if is_multi:
            if not self.speaker_bar.winfo_ismapped():
                self.speaker_bar.pack(fill="x", pady=(0, 8), before=self.cluster_summary_label)
        else:
            if self.speaker_bar.winfo_ismapped():
                self.speaker_bar.pack_forget()
            self.speaker_filter_var.set("全部人物")

    def _on_speaker_selected(self) -> None:
        selected = self._selected_speaker_label()
        if selected and hasattr(self, "export_speaker"):
            self.export_speaker.set(selected)
        self._render_tree()

    def _apply_speaker_rename_manifest(self, batch_dir: Path, manifest: dict, old_label: str, new_label: str) -> dict:
        clean_new = re.sub(r'[<>:"/\\|?*]+', "_", str(new_label or "").strip()).strip(" .")
        if not clean_new or clean_new in {"其他人物", "_minor_speakers", "_excluded"}:
            raise ValueError("新人物名称无效或为系统保留名称")
        if clean_new == old_label:
            return manifest
        existing_labels = {
            str(r.get("speaker_label") or (r.get("diagnostics") or {}).get("speaker_label") or "").strip()
            for r in (manifest.get("sentences") or ())
            if isinstance(r, dict)
        }
        if clean_new in existing_labels:
            raise ValueError(f"人物「{clean_new}」已存在；如需合并请点击「合并到…」")

        updated = copy.deepcopy(manifest)
        old_rel_dir = ""
        new_rel_dir = ""
        for sp in updated.get("speakers") or ():
            if isinstance(sp, dict) and sp.get("speaker_label") == old_label:
                old_rel_dir = str(sp.get("rel_dir") or "").replace("\\", "/").strip("/")
                sp["speaker_label"] = clean_new
                if old_rel_dir:
                    parent_rel = Path(old_rel_dir).parent
                    new_rel = (parent_rel / clean_new) if str(parent_rel) != "." else Path(clean_new)
                    new_rel_dir = new_rel.as_posix().strip("/")
                    src_dir = (batch_dir / old_rel_dir).resolve()
                    dst_dir = (batch_dir / new_rel_dir).resolve()
                    if src_dir.is_dir() and not dst_dir.exists() and batch_dir.resolve() in dst_dir.parents:
                        dst_dir.parent.mkdir(parents=True, exist_ok=True)
                        src_dir.rename(dst_dir)
                        sp["rel_dir"] = new_rel_dir
                        for seed in sp.get("top_seeds") or ():
                            if isinstance(seed, dict) and str(seed.get("audio_file") or "").startswith(old_rel_dir + "/"):
                                seed["audio_file"] = new_rel_dir + seed["audio_file"][len(old_rel_dir):]
                    else:
                        new_rel_dir = ""

        for row in updated.get("sentences") or ():
            if not isinstance(row, dict):
                continue
            diag = row.setdefault("diagnostics", {})
            row_spk = str(row.get("speaker_label") or diag.get("speaker_label") or "").strip()
            if row_spk == old_label:
                row["speaker_label"] = clean_new
                diag["speaker_label"] = clean_new
                if old_rel_dir and new_rel_dir:
                    for key in ("audio_file", "text_file", "video_file"):
                        val = str(row.get(key) or "").replace("\\", "/")
                        if val.startswith(old_rel_dir + "/"):
                            row[key] = new_rel_dir + val[len(old_rel_dir):]

        m_path = batch_dir / "batch_manifest.json"
        if not m_path.is_file():
            m_path = batch_dir / "manifest.json"
        tmp = m_path.with_name(m_path.name + ".tmp")
        tmp.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, m_path)
        return updated

    def _apply_speaker_merge_manifest(self, batch_dir: Path, manifest: dict, source_label: str, target_label: str) -> dict:
        if not source_label or not target_label or source_label == target_label:
            raise ValueError("请选择两个不同的人物进行合并")
        updated = copy.deepcopy(manifest)
        root_dir = batch_dir.resolve()

        src_entry = None
        dst_entry = None
        remaining_sp: list[dict] = []
        for sp in updated.get("speakers") or ():
            if not isinstance(sp, dict):
                continue
            lbl = str(sp.get("speaker_label") or "").strip()
            if lbl == source_label:
                src_entry = sp
            elif lbl == target_label:
                dst_entry = sp
                remaining_sp.append(sp)
            else:
                remaining_sp.append(sp)

        raw_src_dir = _normalize_rel_path(src_entry.get("rel_dir")) if src_entry else ""
        raw_dst_dir = _normalize_rel_path(dst_entry.get("rel_dir")) if dst_entry else ""
        src_rel_dir = "" if not raw_src_dir or Path(raw_src_dir).is_absolute() else raw_src_dir.strip("/")
        dst_rel_dir = "" if not raw_dst_dir or Path(raw_dst_dir).is_absolute() else raw_dst_dir.strip("/")

        can_move_files = False
        src_base: Path | None = None
        if src_rel_dir and dst_rel_dir and src_rel_dir != dst_rel_dir:
            if not _has_unsafe_link_under(root_dir, src_rel_dir) and not _has_unsafe_link_under(root_dir, dst_rel_dir):
                src_base_cand = (root_dir / src_rel_dir).resolve()
                dst_base_cand = (root_dir / dst_rel_dir).resolve()
                if root_dir in src_base_cand.parents and root_dir in dst_base_cand.parents:
                    can_move_files = True
                    src_base = src_base_cand

        moved_map: dict[str, str] = {}
        for row in updated.get("sentences") or ():
            if not isinstance(row, dict):
                continue
            diag = row.setdefault("diagnostics", {})
            row_spk = str(row.get("speaker_label") or diag.get("speaker_label") or "").strip()
            if row_spk != source_label:
                continue
            row["speaker_label"] = target_label
            diag["speaker_label"] = target_label

            if not can_move_files:
                continue
            for key in ("audio_file", "text_file", "video_file"):
                old_rel = _normalize_rel_path(row.get(key))
                if not old_rel:
                    continue
                if old_rel in moved_map:
                    row[key] = moved_map[old_rel]
                    continue
                if not old_rel.startswith(src_rel_dir + "/"):
                    continue
                sub_rel = old_rel[len(src_rel_dir) + 1 :]
                if not sub_rel or Path(sub_rel).is_absolute():
                    continue
                dst_rel_candidate = f"{dst_rel_dir}/{sub_rel}"
                if _has_unsafe_link_under(root_dir, old_rel) or _has_unsafe_link_under(root_dir, dst_rel_candidate):
                    continue
                src_path = (root_dir / old_rel).resolve()
                dst_path = (root_dir / dst_rel_candidate).resolve()
                if root_dir not in src_path.parents or root_dir not in dst_path.parents:
                    continue
                if not src_path.is_file() or _is_link_or_junction(src_path):
                    continue
                final_dst = dst_path
                if final_dst.exists():
                    counter = 1
                    while True:
                        candidate = dst_path.with_name(f"{dst_path.stem}_merged_{counter}{dst_path.suffix}")
                        if not candidate.exists():
                            cand_resolved = candidate.resolve()
                            if root_dir not in cand_resolved.parents:
                                raise ValueError("合并目标路径越界")
                            final_dst = cand_resolved
                            break
                        counter += 1
                final_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src_path), str(final_dst))
                new_rel = final_dst.resolve().relative_to(root_dir).as_posix()
                row[key] = new_rel
                moved_map[old_rel] = new_rel

        if dst_entry is not None and src_entry is not None:
            dst_entry["accepted_count"] = int(dst_entry.get("accepted_count", 0)) + int(src_entry.get("accepted_count", 0))
            dst_entry["total_duration"] = round(
                float(dst_entry.get("total_duration", 0.0)) + float(src_entry.get("total_duration", 0.0)), 3
            )
            merged_seeds: list[dict] = []
            seen_seed_audio: set[str] = set()
            for raw_seed in (*(dst_entry.get("top_seeds") or ()), *(src_entry.get("top_seeds") or ())):
                if len(merged_seeds) >= 6:
                    break
                if not isinstance(raw_seed, dict):
                    continue
                seed_copy = copy.deepcopy(raw_seed)
                af = _normalize_rel_path(seed_copy.get("audio_file"))
                if af in moved_map:
                    af = moved_map[af]
                if not af or af in seen_seed_audio:
                    continue
                if Path(af).is_absolute() or _has_unsafe_link_under(root_dir, af):
                    continue
                seed_resolved = (root_dir / af).resolve()
                if root_dir not in seed_resolved.parents or not seed_resolved.is_file():
                    continue
                norm_af = seed_resolved.relative_to(root_dir).as_posix()
                if norm_af in seen_seed_audio:
                    continue
                seed_copy["audio_file"] = norm_af
                seen_seed_audio.add(norm_af)
                merged_seeds.append(seed_copy)
            dst_entry["top_seeds"] = merged_seeds

        if can_move_files and src_base is not None and src_base.is_dir() and not _is_link_or_junction(src_base):
            src_still_referenced = any(
                _normalize_rel_path(r.get(k)).startswith(src_rel_dir + "/")
                for r in (updated.get("sentences") or ())
                if isinstance(r, dict)
                for k in ("audio_file", "text_file", "video_file")
            )
            stale_meta_names = {"manifest.json", "manifest.csv", "transcript.srt", "stage_audit.json"}
            for dirpath, _dirnames, filenames in os.walk(src_base, topdown=False, followlinks=False):
                d = Path(dirpath)
                try:
                    resolved_d = d.resolve()
                    if root_dir not in resolved_d.parents:
                        continue
                    if not src_still_referenced and moved_map:
                        for fname in filenames:
                            if fname in stale_meta_names:
                                fpath = d / fname
                                if fpath.is_file() and not _is_link_or_junction(fpath):
                                    fpath.unlink(missing_ok=True)
                    if d.is_dir() and not _is_link_or_junction(d) and not any(d.iterdir()):
                        d.rmdir()
                except OSError:
                    continue

        updated["speakers"] = remaining_sp
        m_path = batch_dir / "batch_manifest.json"
        if not m_path.is_file():
            m_path = batch_dir / "manifest.json"
        tmp = m_path.with_name(m_path.name + ".tmp")
        tmp.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, m_path)
        return updated

    def rename_current_speaker(self) -> None:
        if not self.current_batch_path:
            return
        selected = self._selected_speaker_label()
        if not selected:
            messagebox.showinfo("重命名人物", "请先在「当前人物」下拉框中选择一个具体人物，再进行重命名。", parent=self.root)
            return
        new_name = simpledialog.askstring("重命名人物", f"将「{selected}」重命名为：", initialvalue=selected, parent=self.root)
        if not new_name:
            return
        self.flush_pending_save()
        try:
            self._apply_speaker_rename_manifest(self.current_batch_path, self.manifest, selected, new_name)
        except Exception as exc:
            messagebox.showerror("重命名失败", str(exc), parent=self.root)
            return
        self.load_current_batch()
        for disp, lbl in self._speaker_display_to_label.items():
            if lbl == new_name.strip():
                self.speaker_filter_var.set(disp)
                self._on_speaker_selected()
                break

    def merge_current_speaker(self) -> None:
        if not self.current_batch_path:
            return
        source_label = self._selected_speaker_label()
        if not source_label:
            messagebox.showinfo("合并人物", "请先在「当前人物」下拉框中选择要被合并的源人物。", parent=self.root)
            return
        others = [lbl for lbl in self._speaker_labels if lbl != source_label]
        if not others:
            messagebox.showinfo("合并人物", "当前批次没有可合并的其它人物。", parent=self.root)
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("合并同一人物簇")
        dialog.configure(bg=COLORS["bg"])
        dialog.geometry("380x160")
        dialog.transient(self.root)
        dialog.grab_set()
        apply_dark_titlebar(dialog)
        ttk.Label(dialog, text=f"将「{source_label}」的所有片段合并到：", padding=(14, 12)).pack(anchor="w")
        choice_var = tk.StringVar(value=others[0])
        ttk.Combobox(dialog, textvariable=choice_var, state="readonly", values=others, width=28).pack(fill="x", padx=14, pady=(0, 12))
        btn_row = ttk.Frame(dialog, style="Card.TFrame")
        btn_row.pack(fill="x", padx=14, pady=(0, 12))

        def _confirm():
            target_label = choice_var.get()
            dialog.destroy()
            self.flush_pending_save()
            try:
                self._apply_speaker_merge_manifest(self.current_batch_path, self.manifest, source_label, target_label)
            except Exception as exc:
                messagebox.showerror("合并失败", str(exc), parent=self.root)
                return
            self.load_current_batch()
            for disp, lbl in self._speaker_display_to_label.items():
                if lbl == target_label:
                    self.speaker_filter_var.set(disp)
                    self._on_speaker_selected()
                    break

        ttk.Button(btn_row, text="确定合并", style="Accent.TButton", command=_confirm).pack(side="right")
        ttk.Button(btn_row, text="取消", command=dialog.destroy).pack(side="right", padx=(0, 8))

    def _segment_view(self, seg: dict) -> str:
        return seg.get("view") or "A"

    def _row_values(self, seg: dict) -> tuple[object, str, str, str]:
        rev = self.reviews.get(str(seg["ordinal"]), {})
        status_text = LABEL_MAP.get(rev.get("label", ""), "待审")
        dur = f"{seg['duration']:.2f}s" if seg["duration"] else ""
        base_text = (
            (seg.get("prefix", "") + str(rev["revised_text"]))
            if rev.get("revised_text") is not None
            else seg["stt_text"]
        )
        spk_lbl = str(seg.get("speaker_label") or "").strip()
        if spk_lbl and len(getattr(self, "_speaker_labels", ())) >= 2 and not self._selected_speaker_label():
            shown_text = f"[{spk_lbl}] {base_text}"
        else:
            shown_text = base_text
        return (seg["ordinal"], status_text, dur, shown_text)

    def _update_progress_banner(self) -> None:
        total = len(self.segments)
        reviewed = sum(1 for seg in self.segments if self.reviews.get(str(seg["ordinal"]), {}).get("label"))
        self.progress_label.configure(text=f"进度：{reviewed} / {total} 已审")
        if hasattr(self, "review_progress"):
            self.review_progress.configure(value=(reviewed * 100.0 / total) if total else 0.0)

    def _segment_matches_filter(self, seg: dict) -> bool:
        selected_spk = self._selected_speaker_label()
        if selected_spk and str(seg.get("speaker_label") or "").strip() != selected_spk:
            return False
        view = self.filter_var.get()
        view_filter = {"主输出": "A", "其余单句": "remaining", "已保存候选": "B", "已撤下片段": "removed"}.get(view)
        if view_filter and self._segment_view(seg) != view_filter:
            return False
        rev = self.reviews.get(str(seg["ordinal"]), {})
        lbl = rev.get("label") or ""
        if view in {"高信息量", "未审"} and lbl:
            return False
        if view == "已标目标" and lbl != "correct":
            return False
        if view == "部分混入" and lbl != "partial":
            return False
        if view in {"Gold", "Silver", "Review"}:
            qc = ((seg.get("row") or {}).get("diagnostics") or {}).get("acoustic_qc") or {}
            if qc.get("quality_grade") != view:
                return False
        q = (self.search_var.get() if hasattr(self, "search_var") else "").strip().lower()
        if q:
            hay = f"{seg.get('ordinal', '')} {seg.get('filename', '')} {seg.get('raw_text', '')} {rev.get('revised_text') or ''} {rev.get('partial_text') or ''}".lower()
            if q not in hay:
                return False
        return True

    def _update_tree_row(self, idx: int) -> None:
        """O(1) single-row update instead of rebuilding the entire Treeview."""
        iid = str(idx)
        row_exists = self.tree.exists(iid) if hasattr(self.tree, "exists") else (iid in self.tree.get_children())
        if 0 <= idx < len(self.segments) and row_exists:
            view = self.filter_var.get()
            if view in {"高信息量", "未审", "已标目标", "部分混入"} and not self._segment_matches_filter(self.segments[idx]):
                self.tree.delete(iid)
            else:
                if hasattr(self.tree, "item"):
                    self.tree.item(iid, values=self._row_values(self.segments[idx]))
        self._update_progress_banner()

    def _render_tree(self) -> None:
        self.tree.delete(*self.tree.get_children())
        view = self.filter_var.get()
        view_filter = {"主输出": "A", "其余单句": "remaining", "已保存候选": "B", "已撤下片段": "removed"}.get(view)
        indexed = list(enumerate(self.segments))
        if view == "高信息量":
            indexed.sort(key=lambda item: information_rank(item[1].get("row", {})), reverse=True)
        elif view_filter == "B":
            indexed.sort(key=lambda item: review_rank(item[1].get("row", {})), reverse=True)
        for idx, seg in indexed:
            if not self._segment_matches_filter(seg):
                continue
            self.tree.insert("", "end", iid=str(idx), values=self._row_values(seg))

        visible = self.tree.get_children()
        if self.current_index >= 0 and visible and str(self.current_index) not in visible:
            self.select_segment(int(visible[0]))
        elif str(self.current_index) in visible and self.tree.selection() != (str(self.current_index),):
            self.tree.selection_set(str(self.current_index))
        elif not visible:
            self.current_index = -1
            self.current_audio_file = None
            self.stop_playback()
        self._update_progress_banner()

    def _push_undo(self, ordinals: list[str] | tuple[str, ...]) -> None:
        if not hasattr(self, "_undo_stack"):
            self._undo_stack = []
        snapshot = [
            (str(ord_key), copy.deepcopy(self.reviews.get(str(ord_key))))
            for ord_key in ordinals
        ]
        if snapshot:
            self._undo_stack.append((snapshot, getattr(self, "current_index", -1)))
            if len(self._undo_stack) > 50:
                del self._undo_stack[0]

    def undo_last_action(self) -> None:
        stack = getattr(self, "_undo_stack", None)
        if not stack:
            if hasattr(self, "current_status_var"):
                self.current_status_var.set("没有可撤销的标注操作")
            return
        snapshot, restore_idx = stack.pop()
        for ord_key, old_val in snapshot:
            if old_val is None:
                self.reviews.pop(ord_key, None)
            else:
                self.reviews[ord_key] = old_val
        self._render_tree()
        if hasattr(self, "tree") and 0 <= restore_idx < len(self.segments) and self.tree.exists(str(restore_idx)):
            self.select_segment(restore_idx)
        self._sync_decision_highlight()
        self.save_review(show_prompt=False)
        self.current_status_var.set("已撤销上一次标注操作")

    def trust_main_output(self) -> None:
        if not self.segments:
            return
        pending = [
            seg
            for seg in self.segments
            if self._segment_view(seg) == "A"
            and not self.reviews.get(str(seg["ordinal"]), {}).get("label")
        ]
        if not pending:
            messagebox.showinfo("一键信任主输出", "没有待标注的主输出片段。", parent=self.root)
            return
        if not messagebox.askyesno(
            "一键信任主输出",
            f"将把 {len(pending)} 段未标注的主输出全部标为“目标匹配”，继续？",
            parent=self.root,
        ):
            return
        self._push_undo([str(seg["ordinal"]) for seg in pending])
        for seg in pending:
            self.reviews[str(seg["ordinal"])] = {
                "ordinal": seg["ordinal"],
                "filename": seg["filename"],
                "label": "correct",
            }
        self._render_tree()
        self.save_review(show_prompt=False)
        self._sync_decision_highlight()
        self.current_status_var.set(f"已将 {len(pending)} 段主输出标为目标匹配")

    def trust_borderline(self) -> None:
        pending = [
            seg
            for seg in self.segments
            if high_confidence_borderline(seg.get("row") or {})
            and not self.reviews.get(str(seg["ordinal"]), {}).get("label")
        ]
        if not pending:
            messagebox.showinfo("高分候选", "当前没有待采纳的高分候选片段。", parent=self.root)
            return
        self._push_undo([str(seg["ordinal"]) for seg in pending])
        for seg in pending:
            self.reviews[str(seg["ordinal"])] = dict(
                ordinal=seg["ordinal"], filename=seg["filename"], label="correct"
            )
        self._render_tree()
        if self.save_review(show_prompt=False):
            seconds = sum(seg["duration"] for seg in pending)
            messagebox.showinfo("高分候选", f"已采纳 {len(pending)} 句，共 {seconds:.2f} 秒", parent=self.root)

    @staticmethod
    def _speaker_card_title(speaker: dict) -> str:
        label = str(speaker.get("speaker_label") or "").strip()
        if label:
            episode = str(speaker.get("episode") or "").strip()
            title = label if episode in {".", ""} else f"{label} · {episode}"
            if speaker.get("is_mixed"):
                title += "（小簇汇总）"
            return f" {title} "
        return f" {speaker['episode']} · 簇 #{speaker['cluster_id']} "

    def open_speakers(self) -> None:
        if not self.current_batch_path or self.speaker_busy:
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("角色簇探索 / 导出角色参考种子")
        dialog.configure(bg=COLORS["bg"])
        dialog.geometry("780x520")
        dialog.transient(self.root)
        apply_dark_titlebar(dialog)
        status = tk.StringVar(value="正在扫描角色簇…")
        ttk.Label(dialog, textvariable=status, wraplength=740).pack(fill="x", padx=14, pady=10)
        form = ScrollableForm(dialog)
        form.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        batch = self.current_batch_path

        def render(speakers):
            status.set(f"发现 {len(speakers)} 个角色簇；每簇最多导出 4 段纯净参考 WAV")
            for speaker in speakers:
                card = ttk.LabelFrame(form.body, text=self._speaker_card_title(speaker), padding=10)
                card.pack(fill="x", padx=8, pady=5)
                summary = (
                    f"{speaker['total_speech_seconds']:.1f}s · {speaker['member_count']} 段 · "
                    f"纯度 {speaker['purity_score']:.3f}\n" + " / ".join(speaker.get("sample_texts", ()))
                )
                ttk.Label(card, text=summary, style="CardText.TLabel", wraplength=690).pack(anchor="w")
                ttk.Button(
                    card,
                    text="导出 Top-4 并设为目标参考音频",
                    style="Accent.TButton",
                    command=lambda key=speaker["key"]: export(key),
                ).pack(anchor="w", pady=(8, 0))

        def exported(result):
            paths = result["paths"]
            warnings = result.get("warnings") or []
            if paths:
                status.set("\n".join(paths))
            elif warnings:
                status.set("\n".join(str(w) for w in warnings))
            else:
                status.set("没有可导出的纯净种子；原音频或切片可能已删除")
            if paths and self.set_references:
                self.set_references(paths)

        def work(fn, callback):
            if self.speaker_busy:
                return
            self.speaker_busy = True
            status.set("正在处理…")

            def run():
                try:
                    self.speaker_events.put((dialog, status, callback, fn(), None))
                except Exception as exc:
                    self.speaker_events.put((dialog, status, callback, None, str(exc)))

            threading.Thread(target=run, daemon=True).start()

        def export(key):
            work(lambda: export_batch_seeds(batch, [key]), exported)

        work(lambda: discover_batch_speakers(batch), render)

    def _on_waveform_intervals(self, intervals: list[list[float]]) -> bool:
        if not 0 <= self.current_index < len(self.segments):
            return False
        seg = self.segments[self.current_index]
        ordinal_str = str(seg["ordinal"])
        if not intervals:
            self._clear_partial_intervals()
            return True
        previous = self.reviews.get(ordinal_str, {})
        prev_intervals = previous.get("partial_intervals") or (
            [[previous["partial_start"], previous["partial_end"]]]
            if previous.get("label") == "partial" and previous.get("partial_end", 0) > (previous.get("partial_start") or 0)
            else []
        )
        try:
            partial_data = {
                "partial_intervals": intervals,
                "partial_start": intervals[0][0],
                "partial_end": intervals[0][1],
            }
            partial_intervals({"start": 0.0, "end": seg["duration"]}, partial_data)
            if not any(
                b - a >= 0.35 - 1e-9
                for a, b in partial_keep_segments({"start": 0.0, "end": seg["duration"]}, partial_data)
            ):
                raise ValueError("保留段不足 0.35 秒或污染区间覆盖了整句，请改选 [2] 整句非目标")
        except ValueError as exc:
            self.waveform.set_intervals(prev_intervals)
            self.current_status_var.set(f"区间无效：{exc}")
            return False
        self._push_undo([ordinal_str])
        self.reviews[ordinal_str] = {
            "revised_text": previous.get("revised_text"),
            "partial_text": previous.get("partial_text", ""),
            "boundary_adjust": previous.get("boundary_adjust"),
            "ordinal": seg["ordinal"],
            "filename": seg["filename"],
            "label": "partial",
            **partial_data,
        }
        self._update_tree_row(self.current_index)
        self._sync_decision_highlight()
        self.stt_display.configure(state="normal")
        self.keep_play_button.configure(state="normal")
        self.clear_partial_button.configure(state="normal")
        self.save_review(show_prompt=False)
        spans_text = "; ".join(f"{a:.2f}-{b:.2f}s" for a, b in intervals)
        self.current_status_var.set(f"已标记污染区间：{spans_text}（可点“试听保留段”核对）")
        return True

    def _clear_partial_intervals(self) -> None:
        if not 0 <= self.current_index < len(self.segments):
            return
        seg = self.segments[self.current_index]
        ordinal_str = str(seg["ordinal"])
        review = self.reviews.get(ordinal_str)
        if review and review.get("label") == "partial":
            self._push_undo([ordinal_str])
            self.reviews.pop(ordinal_str, None)
            self.save_review(show_prompt=False)
        self.waveform.set_intervals([])
        self.keep_play_button.configure(state="disabled")
        self.clear_partial_button.configure(state="disabled")
        self._update_tree_row(self.current_index)
        self._sync_decision_highlight()
        self.current_status_var.set("已清除当前片段的污染区间标记")

    def play_keep_segment(self) -> None:
        if self.current_index < 0:
            return
        seg = self.segments[self.current_index]
        review = self.reviews.get(str(seg["ordinal"]), {})
        if review.get("label") != "partial":
            return
        keep = [
            piece
            for piece in partial_keep_segments({"start": 0.0, "end": seg["duration"]}, review)
            if piece[1] - piece[0] >= 0.35 - 1e-9
        ]
        if not keep:
            messagebox.showinfo("试听保留段", "保留段不足 0.35 秒或污染区间覆盖了整句，没有可导出的干净段。", parent=self.root)
            return
        from launcher.audio_export import write_sequence

        self.stop_playback()
        if self._active_keep_temp is not None:
            try:
                self._active_keep_temp.unlink(missing_ok=True)
                self._temp_playback_files.discard(self._active_keep_temp)
            except OSError:
                pass
            self._active_keep_temp = None

        handle, name = tempfile.mkstemp(prefix="voice_keep_", suffix=".wav")
        os.close(handle)
        temp_path = Path(name)
        self._temp_playback_files.add(temp_path)
        self._active_keep_temp = temp_path
        try:
            duration = write_sequence(seg["file"], name, keep)
            if HAS_WINSOUND:
                winsound.PlaySound(name, winsound.SND_FILENAME | winsound.SND_ASYNC)
                self.playing_until = time.monotonic() + duration
                self.waveform.start_playhead(duration, keep_segments=keep, gap=0.15)
                self.current_status_var.set(f"正在试听 {len(keep)} 个保留段（共 {sum(b - a for a, b in keep):.2f}s）")
        except (ValueError, OSError, RuntimeError) as exc:
            self.current_status_var.set(f"保留段播放失败：{exc}")
        finally:
            def _cleanup(path=temp_path):
                try:
                    if self._active_keep_temp == path and time.monotonic() < self.playing_until:
                        return
                    path.unlink(missing_ok=True)
                    self._temp_playback_files.discard(path)
                except OSError:
                    pass

            self.root.after(max(15000, round((seg["duration"] + len(keep)) * 1000)), _cleanup)

    def cleanup_temp_files(self) -> None:
        self.stop_playback()
        for path in list(self._temp_playback_files):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            self._temp_playback_files.discard(path)

    def _on_tree_select(self, _event=None) -> None:
        sel = self.tree.selection()
        if sel:
            idx = int(sel[0])
            if idx != self.current_index:
                self.select_segment(idx)

    def _refresh_diagnostics_panel(self) -> None:
        if not 0 <= self.current_index < len(self.segments):
            self.diag_frame.pack_forget()
            return
        seg = self.segments[self.current_index]
        if self.blind_mode_var.get():
            self.diag_frame.pack_forget()
            return
        score_s = f"{seg['score']:.3f}" if seg.get("score") is not None else "—"
        diagnostics = (seg.get("row") or {}).get("diagnostics") or {}
        qc = diagnostics.get("acoustic_qc") or {}
        grade = qc.get("quality_grade", "—")
        badge = {"Gold": "🏅 Gold", "Silver": "🥈 Silver", "Review": "⚠️ Review"}.get(grade, "—")
        snr = qc.get("snr_db", "—")
        self.diag_label.configure(
            text=f"{badge}   ·   SNR {snr} dB   ·   来源 {seg.get('pathway', '双路')}   ·   声纹分 {score_s}"
        )
        self.diag_frame.pack(fill="x", pady=(0, 8), before=self.waveform.master)

    def _sync_decision_highlight(self) -> None:
        active = None
        if 0 <= self.current_index < len(self.segments):
            active = self.reviews.get(str(self.segments[self.current_index]["ordinal"]), {}).get("label")
        for key, btn in self._decision_buttons.items():
            btn.set_active(key == active)

    def select_segment(self, idx: int) -> None:
        if idx < 0 or idx >= len(self.segments):
            return
        self.stop_playback()
        self.current_index = idx
        seg = self.segments[idx]
        self.current_audio_file = seg["file"]

        if self.tree.exists(str(idx)):
            if self.tree.selection() != (str(idx),):
                self.tree.selection_set(str(idx))
            self.tree.see(str(idx))

        dur_text = f"{seg['duration']:.2f}s" if seg["duration"] else ""
        self.current_title_label.configure(text=f"#{seg['ordinal']:03d}  {seg['filename']}  ({dur_text})")
        review = self.reviews.get(str(seg["ordinal"]), {})
        row = seg.get("row", {})
        self.stt_var.set(
            (review.get("partial_text") or "")
            if review.get("label") == "partial" and review.get("partial_text") is not None and review.get("partial_text") != ""
            else review.get("revised_text")
            if review.get("revised_text") is not None
            else row.get("text") or row.get("whisper_text") or seg.get("raw_text", "")
        )
        self.stt_display.configure(state="normal" if review.get("label") in {"correct", "partial"} else "readonly")

        self._refresh_diagnostics_panel()
        self._sync_decision_highlight()

        intervals = review.get("partial_intervals") or (
            [[review["partial_start"], review["partial_end"]]]
            if review.get("label") == "partial" and review.get("partial_end", 0) > (review.get("partial_start") or 0)
            else []
        )
        stem_path, core_start, core_end, pad_max = self._stem_context_for_seg(seg)
        adj = review.get("boundary_adjust") if isinstance(review.get("boundary_adjust"), dict) else {}
        l_del = float(adj.get("left_delta", 0.0) or 0.0)
        r_del = float(adj.get("right_delta", 0.0) or 0.0)
        self.waveform.load_audio(
            seg["file"],
            duration_hint=seg["duration"],
            intervals=intervals,
            context_source=stem_path,
            core_start=core_start,
            core_end=core_end,
            pad_left=pad_max if stem_path is not None else 0.0,
            pad_right=pad_max if stem_path is not None else 0.0,
            left_delta=l_del,
            right_delta=r_del,
        )
        self._update_boundary_status(l_del, r_del)
        if self.waveform._duration > seg["duration"] and stem_path is None:
            seg["duration"] = self.waveform._duration
            self.current_title_label.configure(text=f"#{seg['ordinal']:03d}  {seg['filename']}  ({seg['duration']:.2f}s)")
        has_partial = review.get("label") == "partial" and bool(intervals)
        self.keep_play_button.configure(state="normal" if has_partial else "disabled")
        self.clear_partial_button.configure(state="normal" if has_partial else "disabled")
        if self.notebook.select() == str(self.tab_frame):
            self.play_current()

    def _stem_context_for_seg(self, seg: dict) -> tuple[Path | None, float, float, float]:
        row = seg.get("row") or {}
        diag = row.get("diagnostics") or {}
        if not isinstance(diag, dict):
            diag = {}
        src_span = diag.get("source_span") or [row.get("start", 0.0), row.get("end", 0.0)]
        try:
            c_start, c_end = float(src_span[0]), float(src_span[1])
        except (TypeError, ValueError, IndexError):
            return None, 0.0, 0.0, 0.0
        if c_end <= c_start:
            return None, 0.0, 0.0, 0.0
        pad_max = float(diag.get("context_pad_max_seconds") or 0.8)
        candidates: list[Path] = []
        raw_master = diag.get("aligned_vocal_audio")
        if raw_master:
            candidates.append(Path(str(raw_master)))
        seg_file = seg.get("file")
        if isinstance(seg_file, Path):
            candidates.append(seg_file.parent.parent / "_masters" / "target_vocals.wav")
        if self.current_batch_path is not None:
            candidates.append(self.current_batch_path / "_masters" / "target_vocals.wav")
        for cand in candidates:
            try:
                if cand.is_file():
                    return cand, c_start, c_end, pad_max
            except OSError:
                continue
        return None, 0.0, 0.0, 0.0

    def _update_boundary_status(self, l_del: float, r_del: float) -> None:
        has_adj = abs(l_del) > 1e-4 or abs(r_del) > 1e-4
        if hasattr(self, "boundary_label_var"):
            self.boundary_label_var.set(
                f"边界: {l_del:+.2f}s / {r_del:+.2f}s" if has_adj else "边界: 原始 ±0.00s"
            )
        if hasattr(self, "reset_boundary_button"):
            self.reset_boundary_button.configure(state="normal" if has_adj else "disabled")

    def _on_boundary_changed(self, left_delta: float, right_delta: float) -> None:
        if not 0 <= self.current_index < len(self.segments):
            return
        seg = self.segments[self.current_index]
        ordinal_str = str(seg["ordinal"])
        self._push_undo([ordinal_str])
        prev = self.reviews.get(ordinal_str)
        entry = dict(prev) if isinstance(prev, dict) else {
            "ordinal": seg["ordinal"],
            "filename": seg["filename"],
            "label": "correct",
        }
        entry["boundary_adjust"] = {"left_delta": round(float(left_delta), 4), "right_delta": round(float(right_delta), 4)}
        self.reviews[ordinal_str] = entry
        self._update_boundary_status(float(left_delta), float(right_delta))
        self._update_tree_row(self.current_index)
        self._sync_decision_highlight()
        self.stt_display.configure(state="normal" if entry.get("label") in {"correct", "partial"} else "readonly")
        self.save_review(show_prompt=False)
        self.play_current(0.0)

    def _reset_boundary_adjust(self) -> None:
        if not 0 <= self.current_index < len(self.segments):
            return
        seg = self.segments[self.current_index]
        ordinal_str = str(seg["ordinal"])
        prev = self.reviews.get(ordinal_str)
        if not prev or "boundary_adjust" not in prev:
            return
        self._push_undo([ordinal_str])
        prev.pop("boundary_adjust", None)
        self.waveform.set_boundary_deltas(0.0, 0.0)
        self._update_boundary_status(0.0, 0.0)
        self.save_review(show_prompt=False)
        self.play_current(0.0)

    def _on_waveform_seek(self, offset_sec: float) -> None:
        self.play_current(seek_offset=max(0.0, float(offset_sec)))

    def _current_speed(self) -> float:
        try:
            return float(str(self.speed_var.get() if hasattr(self, "speed_var") else "1.0x").rstrip("xX"))
        except ValueError:
            return 1.0

    def play_current(self, seek_offset: float = 0.0) -> None:
        if not 0 <= self.current_index < len(self.segments) or not self.current_audio_file or not self.current_audio_file.exists():
            return
        seg = self.segments[self.current_index]
        review = self.reviews.get(str(seg["ordinal"]), {})
        adj = review.get("boundary_adjust") if isinstance(review.get("boundary_adjust"), dict) else {}
        l_del = float(adj.get("left_delta", 0.0) or 0.0)
        r_del = float(adj.get("right_delta", 0.0) or 0.0)
        speed = self._current_speed()
        seek = max(0.0, float(seek_offset))
        has_adj = abs(l_del) > 1e-4 or abs(r_del) > 1e-4

        if HAS_WINSOUND:
            self.stop_playback()
            try:
                if not has_adj and seek <= 1e-3 and abs(speed - 1.0) < 1e-3:
                    winsound.PlaySound(str(self.current_audio_file), winsound.SND_FILENAME | winsound.SND_ASYNC)
                    duration = seg["duration"]
                    self.playing_until = time.monotonic() + duration if duration > 0 else float("inf")
                    self.waveform.start_playhead(duration, offset=0.0, speed=1.0)
                    self.current_status_var.set(f"正在播放 #{seg['ordinal']:03d}")
                    return

                from launcher.audio_export import prepare_playback_wav
                stem_path, c_start, c_end, _ = self._stem_context_for_seg(seg)
                if stem_path is not None and c_end > c_start:
                    src = stem_path
                    slice_start = max(0.0, c_start + l_del + seek)
                    slice_end = max(slice_start + 0.05, c_end + r_del)
                else:
                    src = self.current_audio_file
                    slice_start = max(0.0, max(0.0, l_del) + seek)
                    slice_end = max(slice_start + 0.05, seg["duration"] + min(0.0, r_del))

                if getattr(self, "_active_play_temp", None) is not None:
                    try:
                        self._active_play_temp.unlink(missing_ok=True)
                        self._temp_playback_files.discard(self._active_play_temp)
                    except OSError:
                        pass
                handle, name = tempfile.mkstemp(prefix="voice_play_", suffix=".wav")
                os.close(handle)
                temp_path = Path(name)
                self._temp_playback_files.add(temp_path)
                self._active_play_temp = temp_path
                wall_dur = prepare_playback_wav(src, temp_path, start=slice_start, end=slice_end, speed=speed)
                winsound.PlaySound(name, winsound.SND_FILENAME | winsound.SND_ASYNC)
                self.playing_until = time.monotonic() + wall_dur if wall_dur > 0 else float("inf")
                self.waveform.start_playhead(wall_dur, offset=seek, speed=speed)
                self.current_status_var.set(
                    f"正在播放 #{seg['ordinal']:03d} ({speed:.2g}x" + (f" · 从 {seek:.2f}s" if seek > 0 else "") + ")"
                )
            except Exception as exc:
                self.current_status_var.set(f"播放失败：{exc}")

    def stop_playback(self) -> None:
        if HAS_WINSOUND:
            winsound.PlaySound(None, 0)
        self.playing_until = 0.0
        if hasattr(self, "waveform"):
            self.waveform.stop_playhead()

    def toggle_play(self) -> None:
        if time.monotonic() < self.playing_until:
            self.stop_playback()
        else:
            self.play_current()

    def replay_current(self) -> None:
        if (
            self.current_index >= 0
            and self.reviews.get(str(self.segments[self.current_index]["ordinal"]), {}).get("label") == "partial"
        ):
            self.play_keep_segment()
        else:
            self.play_current()

    def _step(self, delta: int) -> None:
        visible = list(self.tree.get_children())
        current = str(self.current_index)
        if current in visible:
            position = visible.index(current) + delta
            if 0 <= position < len(visible):
                self.select_segment(int(visible[position]))

    def prev_segment(self) -> None:
        self._step(-1)

    def next_segment(self) -> None:
        self._step(1)

    def _on_key(self, event):
        if not hasattr(event.widget, "winfo_toplevel"):
            return
        if self.notebook.select() != str(self.tab_frame) or event.widget.winfo_toplevel() != self.root:
            return
        wclass = event.widget.winfo_class()
        key = event.keysym.lower()
        if (event.state & 0x4) and not (event.state & 0x20008) and key == "z" and wclass not in {"Entry", "TEntry", "Text"}:
            self.undo_last_action()
            return "break"
        if wclass in {"Entry", "TEntry", "Text", "TCombobox", "Spinbox", "TSpinbox"} or (
            event.state & 0x2000C
        ):
            return
        labels = dict(zip("123456", ("correct", "wrong", "partial", "singing", "overlap", "skip")))
        actions = {
            "space": self.toggle_play,
            "r": self.replay_current,
            "up": self.prev_segment,
            "w": self.prev_segment,
            "down": self.next_segment,
            "s": self.next_segment,
        }
        if key in labels:
            self.apply_decision(labels[key])
        elif key in actions:
            actions[key]()
        else:
            return
        return "break"

    def _bind_review_keys(self, widget) -> None:
        widget.bind("<KeyPress>", self._on_key, add="+")
        for child in widget.winfo_children():
            self._bind_review_keys(child)

    def apply_decision(self, label: str) -> None:
        if self.current_index < 0 or self.current_index >= len(self.segments):
            return
        seg = self.segments[self.current_index]
        ordinal_str = str(seg["ordinal"])
        partial = {}
        if label == "partial":
            previous = self.reviews.get(ordinal_str, {})
            ranges = previous.get("partial_intervals") or (
                [[previous["partial_start"], previous["partial_end"]]]
                if previous.get("partial_end") is not None
                else []
            )
            value = simpledialog.askstring(
                "污染区间（也可直接在波形上鼠标拖拽标记）",
                "输入一个或多个他人混入区间（秒），例如 0.5-1.2; 2.8-3.4",
                parent=self.root,
                initialvalue="; ".join(f"{a:.2f}-{b:.2f}" for a, b in ranges),
            )
            if value is None:
                return
            try:
                intervals = []
                for part in re.split("[;；]", value):
                    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*", part)
                    if not match:
                        raise ValueError("区间格式无效")
                    intervals.append([float(match[1]), float(match[2])])
                partial = {
                    "partial_intervals": intervals,
                    "partial_start": intervals[0][0],
                    "partial_end": intervals[0][1],
                }
                partial_intervals({"start": 0.0, "end": seg["duration"]}, partial)
                if not any(
                    b - a >= 0.35 - 1e-9
                    for a, b in partial_keep_segments({"start": 0.0, "end": seg["duration"]}, partial)
                ):
                    raise ValueError("保留段不足 0.35 秒或污染区间覆盖了整句，请改选 [2] 整句非目标")
                text = simpledialog.askstring(
                    "保留段文本（可选）",
                    "填写保留音频对应文本；多个保留段请用 ;; 分隔，留空则自动匹配词时间戳。",
                    parent=self.root,
                    initialvalue=previous.get("partial_text", ""),
                )
                if text is None:
                    return
                partial["partial_text"] = text
            except ValueError as exc:
                messagebox.showerror("污染区间无效", str(exc), parent=self.root)
                return
        prev_rev = self.reviews.get(ordinal_str, {})
        self._push_undo([ordinal_str])
        self.reviews[ordinal_str] = {
            "revised_text": prev_rev.get("revised_text"),
            **({"boundary_adjust": prev_rev["boundary_adjust"]} if "boundary_adjust" in prev_rev else {}),
            "ordinal": seg["ordinal"],
            "filename": seg["filename"],
            "label": label,
            **partial,
        }

        visible_before = list(self.tree.get_children())
        cur_iid = str(self.current_index)
        next_iid: str | None = None
        if cur_iid in visible_before:
            pos = visible_before.index(cur_iid)
            if pos + 1 < len(visible_before):
                next_iid = visible_before[pos + 1]
            elif pos > 0:
                next_iid = visible_before[pos - 1]

        self._update_tree_row(self.current_index)
        self._sync_decision_highlight()
        current_review = (
            self.reviews.get(str(self.segments[self.current_index]["ordinal"]), {})
            if self.current_index >= 0
            else {}
        )
        self.stt_display.configure(state="normal" if current_review.get("label") in {"correct", "partial"} else "readonly")
        if label == "partial" and partial.get("partial_intervals"):
            self.waveform.set_intervals(partial["partial_intervals"])
            self.keep_play_button.configure(state="normal")
            self.clear_partial_button.configure(state="normal")
        else:
            self.waveform.set_intervals([])
            self.keep_play_button.configure(state="disabled")
            self.clear_partial_button.configure(state="disabled")

        if not self.save_review(show_prompt=False):
            return

        if self.auto_next_var.get() and label != "partial":
            if cur_iid not in self.tree.get_children():
                next_ok = next_iid is not None and (
                    self.tree.exists(next_iid) if hasattr(self.tree, "exists") else (next_iid in self.tree.get_children())
                )
                if next_ok:
                    self.select_segment(int(next_iid))
                elif self.tree.get_children():
                    self.select_segment(int(self.tree.get_children()[0]))
                else:
                    self.current_index = -1
                    self.current_audio_file = None
                    self.stop_playback()
                    self.waveform.load_audio(None)
            else:
                self.next_segment()

    def _revise_transcript(self, _event=None) -> None:
        if not 0 <= self.current_index < len(self.segments):
            return
        review = self.reviews.get(str(self.segments[self.current_index]["ordinal"]))
        if review and review.get("label") in {"correct", "partial"}:
            if review.get("label") == "correct":
                review["revised_text"] = self.stt_var.get()
            else:
                review["partial_text"] = self.stt_var.get()
            self._update_tree_row(self.current_index)
            if self._transcript_save_after is not None:
                try:
                    self.root.after_cancel(self._transcript_save_after)
                except Exception:
                    pass
            self._transcript_save_after = self.root.after(400, self._flush_transcript_save)

    def _flush_transcript_save(self) -> None:
        self._transcript_save_after = None
        self.save_review(show_prompt=False)

    def flush_pending_save(self) -> None:
        if self._transcript_save_after is not None:
            try:
                self.root.after_cancel(self._transcript_save_after)
            except Exception:
                pass
            self._transcript_save_after = None
            if self.current_batch_path:
                self.save_review(show_prompt=False)

    def _on_blind_toggle(self) -> None:
        self._refresh_diagnostics_panel()

    def save_review(self, show_prompt: bool = True) -> bool:
        if not self.current_batch_path:
            return False
        if getattr(self, "_transcript_save_after", None) is not None:
            try:
                self.root.after_cancel(self._transcript_save_after)
            except Exception:
                pass
            self._transcript_save_after = None
        try:
            existing = read_review(self.current_batch_path)
            save_data = {
                **existing,
                "version": "2.0",
                "batch_id": self.current_batch_path.name,
                "reviewer": "desktop_user",
                "updated_at": time.time(),
                "reviews": self.reviews,
            }
            review_file = write_review(self.current_batch_path, save_data)
        except (OSError, ValueError) as exc:
            self.current_status_var.set(f"标注保存失败：{exc}")
            messagebox.showerror("标注未保存", f"{exc}\n已保留原文件，请检查后重试。", parent=self.root)
            return False
        self.current_status_var.set(f"标注已保存：{review_file.name}")
        if show_prompt:
            messagebox.showinfo("成功", f"标注已成功保存至:\n{review_file}", parent=self.root)
        return True

    def open_annotations(self) -> None:
        batch = self.current_batch_path or (self.base_output_dir / "batch")
        directory = review_path(batch).parent
        directory.mkdir(parents=True, exist_ok=True)
        os.startfile(str(directory))

    def export_verified_zip(self) -> None:
        if not self.current_batch_path or self.export_busy:
            return
        if not self.save_review(show_prompt=False):
            return
        annotation_file = review_path(self.current_batch_path)
        fmt_map = {
            "标准 / GPT-SoVITS": "gpt_sovits" if bool(self.gpt_list_var.get()) else "standard",
            "CosyVoice2": "cosyvoice2",
            "Fish-Speech": "fish_speech",
            "F5-TTS": "f5_tts",
            "RVC (免文本)": "rvc",
            "含清洗SRT": "cleaned_srt",
        }
        export_fmt = fmt_map.get(self.export_format_var.get(), "standard")
        output_mode = "folder" if self.output_mode_var.get() == "文件夹直出" else "zip"
        condition_dur = bool(self.condition_duration_var.get())

        if output_mode == "folder":
            destination = filedialog.askdirectory(
                parent=self.root,
                title="选择数据集导出目标文件夹",
                initialdir=str(annotation_file.parent),
            )
        else:
            destination = filedialog.asksaveasfilename(
                parent=self.root,
                title="导出干净数据集 ZIP",
                initialdir=str(annotation_file.parent),
                defaultextension=".zip",
                initialfile=f"{self.current_batch_path.name}_reviewed.zip",
                filetypes=[("数据集 ZIP", "*.zip")],
            )
        if not destination:
            return
        batch = self.current_batch_path
        manifest, reviews = copy.deepcopy(self.manifest), copy.deepcopy(self.reviews)
        selected_spk = self._selected_speaker_label()
        if selected_spk:
            seg_spk = {str(seg["ordinal"]): str(seg.get("speaker_label") or "").strip() for seg in self.segments}
            reviews = {k: v for k, v in reviews.items() if seg_spk.get(str(k)) == selected_spk}
        include_gpt_list = bool(self.gpt_list_var.get())
        min_quality = self.quality_var.get() if self.quality_var.get() != "全部质量" else None
        speaker, language = self.export_speaker.get(), self.export_language.get()
        self.export_busy = True
        self.export_button.configure(state="disabled")
        self.current_status_var.set("正在导出干净干声与训练清单…")

        def run():
            try:
                if getattr(sys, "frozen", False):
                    from launcher.corpus_worker import invoke

                    data = invoke(
                        "export_review",
                        {
                            "batch": str(batch.resolve()),
                            "manifest": manifest,
                            "reviews": reviews,
                            "destination": str(Path(destination).resolve()),
                            "options": {
                                "gpt_sovits_list": include_gpt_list,
                                "min_quality_grade": min_quality,
                                "speaker": speaker,
                                "language": language,
                                "export_format": export_fmt,
                                "output_mode": output_mode,
                                "condition_duration": condition_dur,
                            },
                        },
                    )
                    count, stats = int(data["count"]), data["stats"]
                else:
                    from launcher.review_export import export_review_zip

                    stats = {}
                    count = export_review_zip(
                        batch,
                        manifest,
                        reviews,
                        Path(destination),
                        include_material=False,
                        gpt_sovits_list=include_gpt_list,
                        min_quality_grade=min_quality,
                        speaker=speaker,
                        language=language,
                        stats=stats,
                        export_format=export_fmt,
                        output_mode=output_mode,
                        condition_duration=condition_dur,
                    )
                mode_label = "文件夹直出" if output_mode == "folder" else "ZIP 内"
                message = (
                    f"已导出 {count} 段合格干声音频（格式：{export_fmt}）\n"
                    f"有效训练条数：{stats['valid_count']}；总净时长：{stats['total_duration_seconds']:.2f} 秒\n"
                    f"清单（{mode_label}）：\n{stats['slicer_opt_path']}\n{stats['metadata_path']}\n{destination}"
                )
                self.export_events.put((True, message))
            except Exception as exc:
                self.export_events.put((False, str(exc)))

        threading.Thread(target=run, daemon=True).start()

    def _poll_export(self) -> None:
        while not self.speaker_events.empty():
            dialog, status, callback, result, error = self.speaker_events.get_nowait()
            self.speaker_busy = False
            if dialog.winfo_exists():
                if error:
                    status.set("角色探索失败：" + error)
                else:
                    callback(result)
        while not self.export_events.empty():
            ok, message = self.export_events.get_nowait()
            self.export_busy = False
            self.export_button.configure(state="normal")
            self.current_status_var.set("数据集导出完成" if ok else "数据集导出失败")
            (messagebox.showinfo if ok else messagebox.showerror)("导出结果", message, parent=self.root)
        self.root.after(250, self._poll_export)
