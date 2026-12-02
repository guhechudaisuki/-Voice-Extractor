"""Obsidian Studio software update & incremental patching dialog."""
from __future__ import annotations

from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Callable

from launcher.app_updater import (
    UpdatePlan,
    apply_update_plan,
    compute_update_plan,
    fetch_remote_manifest,
    format_bytes,
    local_version_info,
)
from launcher.desktop_theme import COLORS, FONT_MONO, FONT_UI, apply_dark_titlebar, scaled


class UpdaterDialog:
    """Modal/non-blocking dark-themed updater window supporting check, diff preview, incremental patch & restart."""

    def __init__(
        self,
        parent: tk.Tk,
        install_root: Path,
        *,
        is_busy_provider: Callable[[], bool] | None = None,
        on_relaunch_requested: Callable[[], None] | None = None,
        on_version_updated: Callable[[str], None] | None = None,
        initial_plan: UpdatePlan | None = None,
    ) -> None:
        self.parent = parent
        self.install_root = install_root.resolve()
        self.is_busy_provider = is_busy_provider
        self.on_relaunch_requested = on_relaunch_requested
        self.on_version_updated = on_version_updated
        self.plan: UpdatePlan | None = initial_plan
        self.working = False
        self.ready_to_restart = False
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()

        self.win = tk.Toplevel(parent)
        self.win.title("软件更新 · Voice Extractor")
        self.win.configure(bg=COLORS["bg"])
        w, h = scaled(parent, 640), scaled(parent, 500)
        px = parent.winfo_rootx() + max(20, (parent.winfo_width() - w) // 2)
        py = parent.winfo_rooty() + max(20, (parent.winfo_height() - h) // 2)
        self.win.geometry(f"{w}x{h}+{px}+{py}")
        self.win.minsize(scaled(parent, 540), scaled(parent, 420))
        self.win.transient(parent)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        apply_dark_titlebar(self.win)

        info = local_version_info(self.install_root)
        self.headline_var = tk.StringVar(value="正在连接远端检查更新……")
        self.subline_var = tk.StringVar(value=f"当前版本：v{info['version']}（Build {info['build']}）")
        self.status_var = tk.StringVar(value="正在获取更新清单…")

        self._build_ui()
        self.win.after(80, self._poll_queue)
        if self.plan is not None:
            self._render_plan(self.plan)
        else:
            self.start_check()

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.win, padding=22)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(2, weight=1)

        # Header Card
        head_card = ttk.Frame(outer, style="Card.TFrame", padding=16)
        head_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        head_card.columnconfigure(0, weight=1)

        ttk.Label(head_card, textvariable=self.headline_var, font=(FONT_UI, 13, "bold"), background=COLORS["surface"]).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(head_card, textvariable=self.subline_var, style="CardMuted.TLabel").grid(
            row=1, column=0, sticky="w", pady=(4, 0)
        )

        # Changelog & Incremental File List
        ttk.Label(outer, text="更新内容与变更文件明细", style="CardTitle.TLabel").grid(
            row=1, column=0, sticky="w", pady=(0, 6)
        )
        detail_frame = ttk.Frame(outer, style="Card.TFrame")
        detail_frame.grid(row=2, column=0, sticky="nsew")
        detail_frame.columnconfigure(0, weight=1)
        detail_frame.rowconfigure(0, weight=1)

        self.detail_text = tk.Text(
            detail_frame,
            height=11,
            relief="flat",
            background=COLORS["console_bg"],
            foreground=COLORS["console_fg"],
            font=(FONT_MONO, 9),
            padx=12,
            pady=10,
            wrap="word",
            state="disabled",
        )
        scroll = ttk.Scrollbar(detail_frame, orient="vertical", command=self.detail_text.yview)
        self.detail_text.configure(yscrollcommand=scroll.set)
        self.detail_text.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")

        # Progress & Action Row
        bottom = ttk.Frame(outer)
        bottom.grid(row=3, column=0, sticky="ew", pady=(14, 0))
        bottom.columnconfigure(0, weight=1)

        self.progress = ttk.Progressbar(bottom, maximum=100)
        self.progress.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))

        ttk.Label(bottom, textvariable=self.status_var, style="CardMuted.TLabel").grid(row=1, column=0, sticky="w")

        btn_bar = ttk.Frame(bottom)
        btn_bar.grid(row=1, column=1, sticky="e")
        self.recheck_btn = ttk.Button(btn_bar, text="重新检查", command=self.start_check)
        self.recheck_btn.pack(side="left", padx=(0, 8))
        self.close_btn = ttk.Button(btn_bar, text="关闭", command=self.close)
        self.close_btn.pack(side="left", padx=(0, 8))
        self.primary_btn = ttk.Button(
            btn_bar,
            text="检查中…",
            style="Accent.TButton",
            command=self._on_primary_action,
            state="disabled",
        )
        self.primary_btn.pack(side="left")

    def _set_details(self, lines: list[str]) -> None:
        self.detail_text.configure(state="normal")
        self.detail_text.delete("1.0", "end")
        self.detail_text.insert("end", "\n".join(lines))
        self.detail_text.configure(state="disabled")

    def start_check(self) -> None:
        if self.working:
            return
        self.working = True
        self.ready_to_restart = False
        self.progress.configure(mode="indeterminate")
        self.progress.start(12)
        self.headline_var.set("正在检查远端新版本……")
        self.status_var.set("正在校验远端更新清单与本地文件差异…")
        self.recheck_btn.configure(state="disabled")
        self.primary_btn.configure(text="检查中…", state="disabled")
        self._set_details(["正在连接 GitHub 更新源并对比本地 SHA-256 指纹……"])

        root_dir = self.install_root

        def worker() -> None:
            try:
                manifest = fetch_remote_manifest()
                plan = compute_update_plan(root_dir, manifest)
                self.events.put(("plan_ready", plan))
            except Exception as exc:
                self.events.put(("check_error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _render_plan(self, plan: UpdatePlan) -> None:
        self.plan = plan
        self.progress.stop()
        self.progress.configure(mode="determinate", value=0)
        self.recheck_btn.configure(state="normal")

        if not plan.has_update:
            self.headline_var.set(f"✅ 当前已是最新版本（v{plan.current_version}）")
            self.subline_var.set(
                f"Build {plan.current_build}  ·  全部组件与核心脚本均已与远端最新清单一致"
            )
            lines = ["当前无需下载任何文件。"]
            if plan.changelog:
                lines.append("\n本版本主要特性：")
                lines.extend(f"  • {item}" for item in plan.changelog)
            self._set_details(lines)
            self.status_var.set("本地文件完整性与版本号均处于最新状态")
            self.primary_btn.configure(text="已是最新", state="disabled", command=self._on_primary_action)
            return

        dl_str = format_bytes(plan.download_bytes)
        file_cnt = len(plan.changed_files)
        if plan.is_newer_version:
            self.headline_var.set(f"⬆️ 发现新版本 v{plan.remote_version}（当前 v{plan.current_version}）")
        else:
            self.headline_var.set(f"🔧 发现 {file_cnt} 个组件可增量同步（v{plan.remote_version}）")

        parts_desc = []
        if file_cnt:
            parts_desc.append(f"{file_cnt} 个变更文件")
        if plan.removed_files:
            parts_desc.append(f"清理 {len(plan.removed_files)} 个旧文件")
        if plan.exe_update is not None:
            parts_desc.append("含新版 EXE 启动器")
        summary_scope = "、".join(parts_desc) if parts_desc else "版本元数据同步"
        self.subline_var.set(f"增量更新仅需下载 {dl_str}（{summary_scope}，无需重下 226 MB 完整资源包）")

        lines: list[str] = []
        if plan.published_at:
            lines.append(f"发布时间：{plan.published_at}" + (f"  ({plan.commit})" if plan.commit else ""))
            lines.append("")
        if plan.changelog:
            lines.append("【更新说明】")
            for item in plan.changelog:
                lines.append(f"  • {item}")
            lines.append("")
        if plan.changed_files:
            lines.append(f"【待增量更新文件 ({len(plan.changed_files)})】")
            for item in plan.changed_files[:40]:
                tag = "新增" if item.action == "add" else "更新"
                lines.append(f"  [{tag}] {item.path}  ({format_bytes(item.size)})")
            if len(plan.changed_files) > 40:
                lines.append(f"  … 其余 {len(plan.changed_files) - 40} 个文件")
        if plan.exe_update is not None:
            lines.append(f"  [外壳] VoiceExtractor.exe  ({format_bytes(plan.exe_update.size)})")
        if plan.removed_files:
            lines.append(f"\n【待清理旧文件 ({len(plan.removed_files)})】")
            for rel in plan.removed_files[:15]:
                lines.append(f"  [移除] {rel}")

        self._set_details(lines)
        self.status_var.set(f"准备就绪：增量下载大小 {dl_str}")
        self.primary_btn.configure(text=f"立即增量更新 ({dl_str})", state="normal", command=self._on_primary_action)

    def _on_primary_action(self) -> None:
        if self.ready_to_restart:
            if self.on_relaunch_requested is not None:
                self.on_relaunch_requested()
            return
        if self.working or self.plan is None or not self.plan.has_update:
            return
        if self.is_busy_provider and self.is_busy_provider():
            messagebox.showwarning(
                "提取任务进行中",
                "当前正在执行语音提取任务，请等待当前任务完成后再执行增量更新。",
                parent=self.win,
            )
            return

        self.working = True
        self.recheck_btn.configure(state="disabled")
        self.close_btn.configure(state="disabled")
        self.primary_btn.configure(text="正在更新…", state="disabled")
        self.progress.configure(mode="determinate", value=2)

        active_plan = self.plan
        root_dir = self.install_root

        def worker() -> None:
            try:
                res = apply_update_plan(
                    root_dir,
                    active_plan,
                    reporter=lambda frac, msg: self.events.put(("apply_progress", (frac, msg))),
                )
                self.events.put(("apply_done", res))
            except Exception as exc:
                self.events.put(("apply_error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_queue(self) -> None:
        if not self.win.winfo_exists():
            return
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "plan_ready":
                    self.working = False
                    assert isinstance(payload, UpdatePlan)
                    self._render_plan(payload)
                elif kind == "check_error":
                    self.working = False
                    self.progress.stop()
                    self.progress.configure(mode="determinate", value=0)
                    self.recheck_btn.configure(state="normal")
                    self.headline_var.set("无法获取远端更新信息")
                    self.status_var.set("检查更新失败")
                    self._set_details([str(payload)])
                    self.primary_btn.configure(text="重试检查", state="normal", command=self.start_check)
                elif kind == "apply_progress":
                    frac, msg = payload
                    self.progress.configure(value=max(2.0, min(100.0, float(frac) * 100.0)))
                    self.status_var.set(str(msg))
                elif kind == "apply_done":
                    self.working = False
                    self.ready_to_restart = True
                    self.progress.configure(value=100.0)
                    self.close_btn.configure(text="稍后重启", state="normal")
                    res = payload if isinstance(payload, dict) else {}
                    ver = str(res.get("version") or (self.plan.remote_version if self.plan else ""))
                    self.headline_var.set(f"🎉 已完成增量更新至 v{ver}")
                    self.subline_var.set(
                        f"已原子更新 {res.get('updated_files', 0)} 个文件并清理字节码缓存，重启软件即可完整生效。"
                    )
                    self.status_var.set("更新已完成，点击右侧按钮立即重启程序")
                    self.primary_btn.configure(
                        text="立即重启生效",
                        state="normal",
                        command=self._on_primary_action,
                    )
                    if self.on_version_updated and ver:
                        self.on_version_updated(ver)
                elif kind == "apply_error":
                    self.working = False
                    self.recheck_btn.configure(state="normal")
                    self.close_btn.configure(state="normal")
                    self.status_var.set("更新未完成（已自动回滚至更新前状态）")
                    self.primary_btn.configure(text="重试增量更新", state="normal")
                    messagebox.showerror("增量更新失败", f"{payload}\n\n本地原有文件已安全保留。", parent=self.win)
        except queue.Empty:
            pass
        self.win.after(80, self._poll_queue)

    def close(self) -> None:
        if self.working:
            return
        if self.win.winfo_exists():
            self.win.destroy()
