"""Desktop multi-batch corpus merger (deduplication + LUFS mastering)."""
from __future__ import annotations

import json
import queue
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from launcher.desktop_theme import COLORS, FONT_UI, apply_dark_titlebar


class DesktopCorpusTools:
    def __init__(self, review, parent):
        self.review = review
        self.events: queue.Queue = queue.Queue()
        self.busy = False
        self.merge = ttk.Button(parent, text="📦 合并多批次数据集", command=self.choose_batches)
        self.merge.pack(side="left", padx=(6, 0))
        review.root.after(250, self.poll)

    def work(self, operation, callback):
        if self.busy:
            return
        self.busy = True
        self.merge.configure(state="disabled")

        def run():
            try:
                self.events.put((callback, operation(), None))
            except Exception as exc:
                self.events.put((callback, None, str(exc)))

        threading.Thread(target=run, daemon=True).start()

    def poll(self):
        while not self.events.empty():
            callback, result, error = self.events.get_nowait()
            self.busy = False
            self.merge.configure(state="normal")
            if error:
                messagebox.showerror("批次总装失败", error, parent=self.review.root)
            else:
                callback(result)
        self.review.root.after(250, self.poll)

    def choose_batches(self):
        if self.busy or (self.review.current_batch_path and not self.review.save_review(show_prompt=False)):
            return
        from launcher.corpus_worker import execute, invoke, load_batch_manifest
        from launcher.review_store import existing_review_path, read_review

        dialog = tk.Toplevel(self.review.root)
        dialog.title("多批次数据集总装（去重 + 响度统一）")
        dialog.configure(bg=COLORS["bg"])
        dialog.geometry("560x440")
        dialog.transient(self.review.root)
        apply_dark_titlebar(dialog)

        frame = ttk.Frame(dialog, padding=16)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="选择要合并的已复核批次", font=(FONT_UI, 11, "bold")).pack(anchor="w")
        ttk.Label(
            frame,
            text="按住 Ctrl / Shift 可多选；仅导出人工标为目标匹配或已裁切干净的片段，自动去重并统一响度。",
            style="Subtitle.TLabel",
            wraplength=510,
        ).pack(anchor="w", pady=(3, 10))

        choices = [p for p in self.review.batches if existing_review_path(p).is_file()]
        listing = tk.Listbox(frame, selectmode="extended", height=12, exportselection=False, font=(FONT_UI, 9))
        listing.pack(fill="both", expand=True)
        for index, path in enumerate(choices):
            listing.insert("end", path.name)
            if path == self.review.current_batch_path:
                listing.selection_set(index)

        if not choices:
            ttk.Label(frame, text="当前输出目录下暂无已保存标注的批次。", style="Subtitle.TLabel").pack(anchor="w", pady=(6, 0))

        row = ttk.Frame(frame)
        row.pack(fill="x", pady=(12, 8))
        lufs, peak = tk.StringVar(value="-23"), tk.StringVar(value="-1")
        for title, value in (("目标响度 LUFS", lufs), ("真峰值 dBTP", peak)):
            ttk.Label(row, text=title).pack(side="left")
            ttk.Entry(row, textvariable=value, width=8).pack(side="left", padx=(6, 12))
        fmt_var = tk.StringVar(value="standard")
        mode_var = tk.StringVar(value="zip")
        ttk.Label(row, text="格式").pack(side="left")
        ttk.Combobox(row, textvariable=fmt_var, state="readonly", values=("standard", "gpt_sovits", "cosyvoice2", "fish_speech", "f5_tts", "rvc"), width=11).pack(side="left", padx=(4, 10))
        ttk.Label(row, text="输出").pack(side="left")
        ttk.Combobox(row, textvariable=mode_var, state="readonly", values=("zip", "folder"), width=7).pack(side="left", padx=(4, 0))

        def export():
            selected = [choices[i] for i in listing.curselection()]
            if not selected:
                messagebox.showinfo("未选择批次", "请至少选择一个已复核批次。", parent=dialog)
                return
            try:
                target, ceiling = float(lufs.get()), float(peak.get())
            except ValueError:
                messagebox.showerror("参数错误", "响度和真峰值必须是有效数字。", parent=dialog)
                return
            out_mode = mode_var.get()
            if out_mode == "folder":
                destination = filedialog.askdirectory(parent=dialog, title="选择合并数据集导出文件夹")
            else:
                destination = filedialog.asksaveasfilename(
                    parent=dialog,
                    defaultextension=".zip",
                    initialfile="reviewed_corpus.zip",
                    filetypes=[("数据集 ZIP", "*.zip")],
                )
            if not destination:
                return
            try:
                for path in selected:
                    load_batch_manifest(path)
                    read_review(path)
            except (ValueError, OSError) as exc:
                messagebox.showerror("读取失败", str(exc), parent=dialog)
                return
            speaker, language = self.review.export_speaker.get(), self.review.export_language.get()
            quality = {"Gold": "Gold", "Silver": "Silver"}.get(self.review.quality_var.get())
            export_fmt = fmt_var.get()
            dialog.destroy()
            self.review.current_status_var.set("正在合并多批次、去重并统一响度…")
            payload = {
                "batches": [str(path.resolve()) for path in selected],
                "destination": destination,
                "options": dict(
                    speaker=speaker,
                    language=language,
                    target_lufs=target,
                    true_peak=ceiling,
                    min_quality_grade=quality,
                    export_format=export_fmt,
                    output_mode=out_mode,
                ),
            }
            operation = invoke if getattr(sys, "frozen", False) else execute
            self.work(
                lambda: operation("merge", payload),
                lambda data: (
                    self.review.current_status_var.set(
                        f"多批次总装完成：有效 {data['valid_count']} 段，去重 {data['duplicate_count']} 段"
                    ),
                    messagebox.showinfo(
                        "总装完成",
                        f"有效训练段：{data['valid_count']} 段\n自动去重：{data['duplicate_count']} 段\n保存路径：{destination}",
                        parent=self.review.root,
                    ),
                ),
            )

        btn_bar = ttk.Frame(frame)
        btn_bar.pack(fill="x", pady=(6, 0))
        ttk.Button(btn_bar, text="取消", command=dialog.destroy).pack(side="right", padx=(8, 0))
        ttk.Button(btn_bar, text="去重、统一响度并导出", style="Accent.TButton", command=export).pack(side="right")
