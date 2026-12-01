"""Desktop-only preferences and workspace maintenance tab."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import tkinter as tk
from tkinter import messagebox, ttk

from launcher.desktop_settings import load_settings, save_settings, settings_path
from launcher.desktop_theme import COLORS, FONT_UI
from launcher.desktop_widgets import ScrollableForm


class DesktopSettingsTab:
    """桌面端默认参数与缓存维护设置。"""

    def __init__(
        self,
        parent_notebook: ttk.Notebook,
        root: tk.Tk,
        *,
        on_settings_saved=None,
        work_dir_provider=None,
        output_dir_provider=None,
        logs_dir_provider=None,
        is_busy_provider=None,
        check_updates_callback=None,
        version_text_provider=None,
    ) -> None:
        self.root = root
        self.notebook = parent_notebook
        self.on_settings_saved = on_settings_saved
        self.work_dir_provider = work_dir_provider
        self.output_dir_provider = output_dir_provider
        self.logs_dir_provider = logs_dir_provider
        self.is_busy_provider = is_busy_provider
        self.check_updates_callback = check_updates_callback
        self.version_text_provider = version_text_provider
        self.settings = load_settings()

        self.tab_frame = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(self.tab_frame, text="  ⚙️ 偏好设置  ")

        self.blind_mode_var = tk.BooleanVar(value=bool(self.settings.get("blind_mode", True)))
        self.auto_next_var = tk.BooleanVar(value=bool(self.settings.get("auto_next_on_rate", True)))
        self.check_updates_var = tk.BooleanVar(value=bool(self.settings.get("check_updates_on_startup", True)))
        self.threshold_var = tk.DoubleVar(value=float(self.settings.get("speaker_threshold", 0.68)))
        self.silence_min_var = tk.DoubleVar(value=float(self.settings.get("silence_min_seconds", 0.20)))
        self.silence_max_var = tk.DoubleVar(value=float(self.settings.get("silence_max_seconds", 0.85)))
        self.export_rate_var = tk.StringVar(value=str(self.settings.get("export_sample_rate", 16000)))
        self.branch_validation_var = tk.BooleanVar(value=bool(self.settings.get("branch_validation", False)))
        self.cleanup_work_var = tk.BooleanVar(value=bool(self.settings.get("cleanup_work", False)))
        self.status_var = tk.StringVar(value=f"配置文件：{settings_path()}")

        self._build_ui()

    def _build_ui(self) -> None:
        form = ScrollableForm(self.tab_frame, padding=18)
        form.pack(fill="both", expand=True)
        body = form.body
        body.columnconfigure(0, weight=1)

        header = ttk.Frame(body, style="Card.TFrame")
        header.pack(fill="x", pady=(0, 14))
        ttk.Label(header, text="系统偏好与默认提取配置", font=(FONT_UI, 13, "bold"), background=COLORS["surface"]).pack(anchor="w")
        ttk.Label(
            header,
            text="保存后立即同步到提取工作台与试听复核页，并在下次启动时自动生效。",
            style="CardText.TLabel",
        ).pack(anchor="w", pady=(3, 0))

        review_box = ttk.LabelFrame(body, text=" 试听与标注默认行为 ", padding=14)
        review_box.pack(fill="x", pady=(0, 14))
        ttk.Checkbutton(
            review_box,
            text="默认开启盲听模式（隐藏声纹分与质量等级，减少主观偏见）",
            variable=self.blind_mode_var,
        ).pack(anchor="w", pady=(0, 6))
        ttk.Checkbutton(
            review_box,
            text="点击标注或按 1–6 快捷键后自动跳至下一句",
            variable=self.auto_next_var,
        ).pack(anchor="w")

        extract_box = ttk.LabelFrame(body, text=" 提取默认参数（保留纯声学 + 字幕双路引擎） ", padding=14)
        extract_box.pack(fill="x", pady=(0, 14))
        grid = ttk.Frame(extract_box, style="Card.TFrame")
        grid.pack(fill="x", pady=(0, 10))
        ttk.Label(grid, text="默认声纹阈值:", style="CardText.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(grid, from_=0.50, to=0.90, increment=0.01, textvariable=self.threshold_var, width=8).grid(
            row=0, column=1, padx=(6, 18)
        )
        ttk.Label(grid, text="静音下限 (秒):", style="CardText.TLabel").grid(row=0, column=2, sticky="w")
        ttk.Spinbox(grid, from_=0.0, to=3.0, increment=0.05, textvariable=self.silence_min_var, width=8).grid(
            row=0, column=3, padx=(6, 18)
        )
        ttk.Label(grid, text="静音上限 (秒):", style="CardText.TLabel").grid(row=0, column=4, sticky="w")
        ttk.Spinbox(grid, from_=0.0, to=3.0, increment=0.05, textvariable=self.silence_max_var, width=8).grid(
            row=0, column=5, padx=(6, 18)
        )
        ttk.Label(grid, text="默认导出采样率:", style="CardText.TLabel").grid(row=0, column=6, sticky="w")
        ttk.Combobox(
            grid,
            textvariable=self.export_rate_var,
            state="readonly",
            values=("16000", "24000", "32000", "44100", "48000"),
            width=8,
        ).grid(row=0, column=7, padx=(6, 0))

        ttk.Checkbutton(
            extract_box,
            text="默认开启双路合流追加声纹与边界检验（更严格，耗时略增）",
            variable=self.branch_validation_var,
        ).pack(anchor="w", pady=(0, 6))
        ttk.Checkbutton(
            extract_box,
            text="每次提取完成后自动清理 work/ 中间临时分块（推荐，节省磁盘空间）",
            variable=self.cleanup_work_var,
        ).pack(anchor="w")

        maint_box = ttk.LabelFrame(body, text=" 工作目录与缓存维护 ", padding=14)
        maint_box.pack(fill="x", pady=(0, 14))
        btn_row = ttk.Frame(maint_box, style="Card.TFrame")
        btn_row.pack(fill="x")
        ttk.Button(btn_row, text="打开输出目录 (output)", command=lambda: self._open_dir(self.output_dir_provider)).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(btn_row, text="打开日志目录 (logs)", command=lambda: self._open_dir(self.logs_dir_provider)).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(btn_row, text="清理中间工作缓存 (work)", style="Danger.TButton", command=self._clear_work_cache).pack(
            side="left"
        )

        update_box = ttk.LabelFrame(body, text=" 软件版本与在线增量更新 ", padding=14)
        update_box.pack(fill="x", pady=(0, 14))
        upd_top = ttk.Frame(update_box, style="Card.TFrame")
        upd_top.pack(fill="x", pady=(0, 8))
        ver_label = self.version_text_provider() if self.version_text_provider else "Voice Extractor"
        self.version_info_var = tk.StringVar(value=ver_label)
        ttk.Label(upd_top, textvariable=self.version_info_var, style="CardText.TLabel").pack(side="left")
        if self.check_updates_callback is not None:
            ttk.Button(upd_top, text="🔄 立即检查更新", command=self.check_updates_callback).pack(side="right")
        ttk.Checkbutton(
            update_box,
            text="每次启动程序后在后台静默检查远端是否有新版本（有更新时在右上角提示）",
            variable=self.check_updates_var,
        ).pack(anchor="w")

        footer = ttk.Frame(body, style="Card.TFrame")
        footer.pack(fill="x", pady=(6, 0))
        ttk.Label(footer, textvariable=self.status_var, style="CardMuted.TLabel").pack(side="left", anchor="w")
        ttk.Button(footer, text="保存偏好设置", style="Accent.TButton", command=self.save).pack(side="right")

    def _open_dir(self, provider) -> None:
        if not provider:
            return
        path = Path(provider())
        path.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(path))
        except OSError as exc:
            messagebox.showerror("无法打开目录", str(exc), parent=self.root)

    def _clear_work_cache(self) -> None:
        if not self.work_dir_provider:
            return
        if self.is_busy_provider and self.is_busy_provider():
            messagebox.showwarning(
                "任务运行中",
                "当前提取任务仍在运行，请等待任务完成或先中止任务后再清理工作缓存。",
                parent=self.root,
            )
            return
        work_dir = Path(self.work_dir_provider())
        if not work_dir.is_dir():
            messagebox.showinfo("缓存已清空", "当前没有可清理的中间工作目录。", parent=self.root)
            return
        if not messagebox.askyesno(
            "确认清理 work 缓存",
            f"将删除 {work_dir} 内的全部历史中间音频与分块（不影响已导出的 output 结果）。继续？",
            parent=self.root,
        ):
            return
        removed = 0
        for child in list(work_dir.iterdir()):
            if child.name == "desktop_requests":
                continue
            try:
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
                removed += 1
            except OSError:
                pass
        (work_dir / "desktop_requests").mkdir(parents=True, exist_ok=True)
        self.status_var.set(f"已清理 {removed} 个工作缓存项")
        messagebox.showinfo("清理完成", f"已清理 {removed} 个工作缓存项。", parent=self.root)

    def save(self, silent: bool = False) -> None:
        try:
            threshold = float(self.threshold_var.get())
            s_min = float(self.silence_min_var.get())
            s_max = float(self.silence_max_var.get())
            rate = int(self.export_rate_var.get())
        except (TypeError, ValueError, tk.TclError):
            messagebox.showerror("参数无效", "声纹阈值与静音上下限必须为有效数字。", parent=self.root)
            return
        if not 0.50 <= threshold <= 0.90:
            messagebox.showerror("参数无效", "声纹阈值需在 0.50 到 0.90 之间。", parent=self.root)
            return
        if s_min < 0 or s_max < s_min:
            messagebox.showerror("参数无效", "静音下限不能大于静音上限。", parent=self.root)
            return

        updated = {
            **self.settings,
            "blind_mode": bool(self.blind_mode_var.get()),
            "auto_next_on_rate": bool(self.auto_next_var.get()),
            "check_updates_on_startup": bool(self.check_updates_var.get()),
            "speaker_threshold": round(threshold, 2),
            "silence_min_seconds": round(s_min, 2),
            "silence_max_seconds": round(s_max, 2),
            "export_sample_rate": rate,
            "branch_validation": bool(self.branch_validation_var.get()),
            "cleanup_work": bool(self.cleanup_work_var.get()),
        }
        saved_path = save_settings(updated)
        self.settings = load_settings()
        self.status_var.set(f"偏好已保存：{saved_path.name}")
        if self.on_settings_saved:
            self.on_settings_saved(self.settings)
        if not silent:
            messagebox.showinfo("保存成功", "偏好设置已保存并立即生效。", parent=self.root)
