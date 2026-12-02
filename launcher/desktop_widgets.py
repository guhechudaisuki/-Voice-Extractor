"""Reusable Obsidian Studio dark widgets including pure-stdlib WaveformCanvas."""
from __future__ import annotations

from pathlib import Path
import struct
import time
import wave
import tkinter as tk
from tkinter import ttk

from launcher.desktop_theme import COLORS, FONT_MONO, FONT_UI


class ScrollableForm(ttk.Frame):
    def __init__(self, parent, padding=14):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0, background=COLORS["surface"])
        bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.body = ttk.Frame(self.canvas, style="Card.TFrame", padding=padding)
        window = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(window, width=e.width))
        self.winfo_toplevel().bind("<MouseWheel>", self._scroll, add="+")

    def _scroll(self, event):
        try:
            widget = self.winfo_containing(event.x_root, event.y_root)
        except KeyError:
            return
        while widget is not None:
            if isinstance(widget, (tk.Listbox, tk.Text, ttk.Spinbox, ttk.Treeview)):
                return
            if widget is self:
                if self.body.winfo_height() > self.canvas.winfo_height():
                    self.canvas.yview_scroll(-int(event.delta / 120), "units")
                return
            widget = getattr(widget, "master", None)


class StatCard(tk.Frame):
    """Compact dark KPI tile with label and bold monospace value."""

    def __init__(self, parent, title: str, initial: str = "0", accent: str | None = None):
        super().__init__(
            parent,
            bg=COLORS["elevated"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            padx=14,
            pady=10,
        )
        self.value_var = tk.StringVar(value=initial)
        tk.Label(
            self,
            text=title,
            bg=COLORS["elevated"],
            fg=COLORS["text_muted"],
            font=(FONT_UI, 8),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            self,
            textvariable=self.value_var,
            bg=COLORS["elevated"],
            fg=accent or COLORS["text"],
            font=(FONT_MONO, 15, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(2, 0))

    def set(self, value: str) -> None:
        self.value_var.set(value)


class DecisionCardButton(tk.Frame):
    """Dark-studio flat decision tile with crisp hover and active highlight."""

    def __init__(
        self,
        parent,
        *,
        title: str,
        subtitle: str,
        shortcut: str,
        bg: str,
        hover: str,
        fg: str,
        border: str,
        command,
    ) -> None:
        super().__init__(
            parent,
            bg=bg,
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            padx=10,
            pady=8,
            cursor="hand2",
        )
        self._bg = bg
        self._hover = hover
        self._border = border
        self._active = False
        self._command = command

        top = tk.Frame(self, bg=bg)
        top.pack(fill="x")
        self._title_lbl = tk.Label(top, text=title, bg=bg, fg=fg, font=(FONT_UI, 9, "bold"), anchor="w")
        self._title_lbl.pack(side="left")
        self._key_lbl = tk.Label(
            top,
            text=f"[{shortcut}]",
            bg=bg,
            fg=COLORS["text_muted"],
            font=(FONT_MONO, 8, "bold"),
            anchor="e",
        )
        self._key_lbl.pack(side="right")
        self._sub_lbl = tk.Label(
            self,
            text=subtitle,
            bg=bg,
            fg=COLORS["text_secondary"],
            font=(FONT_UI, 8),
            anchor="w",
        )
        self._sub_lbl.pack(fill="x", pady=(3, 0))
        self._children_widgets = (self, top, self._title_lbl, self._key_lbl, self._sub_lbl)
        for widget in self._children_widgets:
            widget.bind("<Enter>", self._on_enter)
            widget.bind("<Leave>", self._on_leave)
            widget.bind("<Button-1>", self._on_click)

    def _paint(self, bg: str, border: str, thickness: int) -> None:
        self.configure(bg=bg, highlightbackground=border, highlightthickness=thickness)
        for widget in self._children_widgets[1:]:
            widget.configure(bg=bg)

    def _on_enter(self, _event=None) -> None:
        self._paint(self._hover, self._border, 2 if self._active else 1)

    def _on_leave(self, _event=None) -> None:
        self._paint(self._bg, self._border if self._active else COLORS["border"], 2 if self._active else 1)

    def _on_click(self, _event=None) -> None:
        if self._command:
            self._command()

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        self._paint(
            self._hover if self._active else self._bg,
            self._border if self._active else COLORS["border"],
            2 if self._active else 1,
        )


def _read_wav_peaks(path: Path, bins: int = 240) -> tuple[list[float], float]:
    """Read PCM WAV amplitude peaks using pure stdlib (zero numpy required)."""
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        total_frames = handle.getnframes()
        if rate <= 0 or total_frames <= 0:
            return [], 0.0
        duration = total_frames / rate
        bins = max(24, min(bins, total_frames))
        frames_per_bin = max(1, total_frames // bins)
        peaks: list[float] = []
        # Sample at most ~120 frames per bin for <5ms decoding even on long clips.
        stride = max(1, frames_per_bin // 80)
        scale = float((1 << (8 * width - 1)) if width > 1 else 128)
        for index in range(bins):
            raw = handle.readframes(frames_per_bin)
            if not raw:
                break
            frame_bytes = channels * width
            count = len(raw) // frame_bytes
            if count <= 0:
                peaks.append(0.0)
                continue
            peak = 0.0
            if width == 2:
                step = stride * channels
                samples = struct.unpack(f"<{count * channels}h", raw[: count * frame_bytes])
                for pos in range(0, len(samples), step):
                    val = abs(samples[pos])
                    if val > peak:
                        peak = val
            elif width == 1:
                step = stride * channels
                for pos in range(0, count * channels, step):
                    val = abs(raw[pos] - 128)
                    if val > peak:
                        peak = val
            elif width == 4:
                step = stride * channels
                samples = struct.unpack(f"<{count * channels}i", raw[: count * frame_bytes])
                for pos in range(0, len(samples), step):
                    val = abs(samples[pos])
                    if val > peak:
                        peak = val
            elif width == 3:
                for pos in range(0, count, stride):
                    base = pos * frame_bytes
                    b0, b1, b2 = raw[base], raw[base + 1], raw[base + 2]
                    signed = b0 | (b1 << 8) | (b2 << 16)
                    if signed & 0x800000:
                        signed -= 0x1000000
                    val = abs(signed)
                    if val > peak:
                        peak = val
            peaks.append(min(1.0, peak / scale))
    return peaks, duration


class WaveformCanvas(tk.Canvas):
    """Interactive studio waveform viewer with playhead and drag-to-mark contamination."""

    def __init__(self, parent, *, on_intervals_changed=None, height: int = 104) -> None:
        super().__init__(
            parent,
            height=height,
            bg=COLORS["console_bg"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            cursor="crosshair",
        )
        self.on_intervals_changed = on_intervals_changed
        self._peaks: list[float] = []
        self._duration: float = 0.0
        self._intervals: list[list[float]] = []
        self._drag_start_x: float | None = None
        self._drag_cur_x: float | None = None
        self._play_started: float = 0.0
        self._play_duration: float = 0.0
        self._play_segments: list[tuple[float, float]] = []
        self._play_gap: float = 0.15
        self._play_after_id: str | None = None

        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<Button-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Button-3>", self._on_right_click)

    def load_audio(self, path: Path | None, duration_hint: float = 0.0, intervals=None) -> None:
        self.stop_playhead()
        self._intervals = [list(pair) for pair in (intervals or ())]
        self._peaks = []
        self._duration = max(0.0, float(duration_hint or 0.0))
        if path is not None and path.is_file():
            try:
                peaks, dur = _read_wav_peaks(path, bins=260)
                self._peaks = peaks
                if dur > 0:
                    self._duration = dur
            except (OSError, EOFError, wave.Error, struct.error):
                self._peaks = []
        self.redraw()

    def set_intervals(self, intervals: list[list[float]]) -> None:
        self._intervals = [list(pair) for pair in intervals]
        self.redraw()

    def start_playhead(
        self,
        duration: float | None = None,
        keep_segments: list[tuple[float, float]] | list[list[float]] | None = None,
        gap: float = 0.15,
    ) -> None:
        self.stop_playhead()
        dur = float(duration if duration is not None else self._duration)
        if dur <= 0:
            return
        self._play_segments = [
            (float(a), float(b))
            for a, b in (keep_segments or ())
            if float(b) > float(a)
        ]
        self._play_gap = max(0.0, float(gap))
        self._play_started = time.monotonic()
        self._play_duration = dur
        self._tick_playhead()

    def stop_playhead(self) -> None:
        if self._play_after_id is not None:
            try:
                self.after_cancel(self._play_after_id)
            except Exception:
                pass
            self._play_after_id = None
        self._play_duration = 0.0
        self._play_segments = []
        self.delete("playhead")

    def _elapsed_to_waveform_sec(self, elapsed: float) -> float:
        if not self._play_segments:
            return elapsed
        cursor = elapsed
        for idx, (seg_a, seg_b) in enumerate(self._play_segments):
            if idx > 0:
                if cursor < self._play_gap:
                    return seg_a
                cursor -= self._play_gap
            seg_len = seg_b - seg_a
            if cursor <= seg_len:
                return seg_a + cursor
            cursor -= seg_len
        return self._play_segments[-1][1]

    def _tick_playhead(self) -> None:
        if self._play_duration <= 0 or not self.winfo_exists():
            return
        elapsed = time.monotonic() - self._play_started
        if elapsed >= self._play_duration:
            self.stop_playhead()
            return
        w = max(1, self.winfo_width())
        h = max(1, self.winfo_height())
        sec = self._elapsed_to_waveform_sec(elapsed)
        x = (sec / max(1e-6, self._duration or self._play_duration)) * w
        self.delete("playhead")
        self.create_line(x, 0, x, h - 18, fill="#60A5FA", width=2, tags="playhead")
        self.create_text(
            min(w - 28, max(28, x)),
            10,
            text=f"{sec:.2f}s",
            fill="#93C5FD",
            font=(FONT_MONO, 8, "bold"),
            tags="playhead",
        )
        self._play_after_id = self.after(40, self._tick_playhead)

    def _x_to_sec(self, x: float) -> float:
        w = max(1, self.winfo_width())
        return max(0.0, min(self._duration, (x / w) * self._duration))

    def _sec_to_x(self, sec: float) -> float:
        w = max(1, self.winfo_width())
        if self._duration <= 0:
            return 0.0
        return max(0.0, min(float(w), (sec / self._duration) * w))

    def _on_press(self, event) -> None:
        if self._duration <= 0:
            return
        self._drag_start_x = float(event.x)
        self._drag_cur_x = float(event.x)

    def _on_drag(self, event) -> None:
        if self._drag_start_x is None or self._duration <= 0:
            return
        self._drag_cur_x = float(event.x)
        self._draw_drag_overlay()

    def _draw_drag_overlay(self) -> None:
        self.delete("drag_overlay")
        if self._drag_start_x is None or self._drag_cur_x is None:
            return
        h = max(2, self.winfo_height())
        wave_h = max(10, h - 20)
        x0, x1 = min(self._drag_start_x, self._drag_cur_x), max(self._drag_start_x, self._drag_cur_x)
        self.create_rectangle(
            x0, 0, x1, wave_h, fill="", outline=COLORS["amber_fg"], width=2, dash=(4, 2), tags="drag_overlay"
        )
        self.create_text(
            (x0 + x1) / 2,
            wave_h - 10,
            text=f"{self._x_to_sec(x0):.2f}s → {self._x_to_sec(x1):.2f}s",
            fill=COLORS["amber_fg"],
            font=(FONT_MONO, 8, "bold"),
            tags="drag_overlay",
        )

    def _on_release(self, event) -> None:
        if self._drag_start_x is None or self._duration <= 0:
            return
        x0, x1 = self._drag_start_x, float(event.x)
        self._drag_start_x = None
        self._drag_cur_x = None
        self.delete("drag_overlay")
        if abs(x1 - x0) < 6:
            return
        start = round(self._x_to_sec(min(x0, x1)), 2)
        end = round(self._x_to_sec(max(x0, x1)), 2)
        if end - start >= 0.05:
            previous = [list(pair) for pair in self._intervals]
            merged = self._merge_intervals([*self._intervals, [start, end]])
            self._intervals = merged
            self.redraw()
            if self.on_intervals_changed:
                accepted = self.on_intervals_changed(list(merged))
                if accepted is False:
                    self._intervals = previous
                    self.redraw()
        else:
            self.redraw()

    def _on_right_click(self, event) -> None:
        if self._duration <= 0 or not self._intervals:
            return
        sec = self._x_to_sec(float(event.x))
        kept = [pair for pair in self._intervals if not (pair[0] <= sec <= pair[1])]
        if len(kept) != len(self._intervals):
            self._intervals = kept
            self.redraw()
            if self.on_intervals_changed:
                self.on_intervals_changed(list(kept))

    @staticmethod
    def _merge_intervals(intervals: list[list[float]]) -> list[list[float]]:
        ordered = sorted((min(a, b), max(a, b)) for a, b in intervals if abs(b - a) >= 0.05)
        merged: list[list[float]] = []
        for a, b in ordered:
            if merged and a <= merged[-1][1] + 0.05:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        return merged

    def redraw(self) -> None:
        self.delete("all")
        w = max(2, self.winfo_width())
        h = max(2, self.winfo_height())
        wave_h = max(10, h - 20)
        mid = wave_h / 2.0

        # Subtle center line and ruler background.
        self.create_rectangle(0, wave_h, w, h, fill=COLORS["surface"], outline="")
        self.create_line(0, mid, w, mid, fill="#1E293B", width=1)
        self.create_line(0, wave_h, w, wave_h, fill=COLORS["border"], width=1)

        if not self._peaks or self._duration <= 0:
            self.create_text(
                w / 2,
                mid,
                text="选择左侧片段后自动显示波形 · 拖拽可标记他人混入区间（右键删除）",
                fill=COLORS["text_muted"],
                font=(FONT_UI, 9),
            )
            return

        # Draw marked contamination intervals first as shaded bands.
        for a, b in self._intervals:
            x0, x1 = self._sec_to_x(a), self._sec_to_x(b)
            self.create_rectangle(x0, 0, x1, wave_h, fill="#4C1D2A", outline=COLORS["rose_border"], width=1)
            if x1 - x0 >= 46:
                self.create_text(
                    (x0 + x1) / 2,
                    12,
                    text=f"{a:.2f}-{b:.2f}s",
                    fill=COLORS["rose_fg"],
                    font=(FONT_MONO, 7, "bold"),
                )

        # Draw waveform bars.
        n = len(self._peaks)
        step = w / max(1, n)
        bar_w = max(1.0, step * 0.72)
        for i, peak in enumerate(self._peaks):
            x = i * step + step / 2.0
            amp = max(1.5, peak * (wave_h * 0.44))
            sec = (i / max(1, n)) * self._duration
            tainted = any(a <= sec <= b for a, b in self._intervals)
            fill = COLORS["rose_fg"] if tainted else "#38BDF8"
            self.create_line(x, mid - amp, x, mid + amp, fill=fill, width=bar_w)

        # Active drag selection overlay.
        if self._drag_start_x is not None and self._drag_cur_x is not None:
            x0, x1 = min(self._drag_start_x, self._drag_cur_x), max(self._drag_start_x, self._drag_cur_x)
            self.create_rectangle(x0, 0, x1, wave_h, fill="", outline=COLORS["amber_fg"], width=2, dash=(4, 2))
            self.create_text(
                (x0 + x1) / 2,
                wave_h - 10,
                text=f"{self._x_to_sec(x0):.2f}s → {self._x_to_sec(x1):.2f}s",
                fill=COLORS["amber_fg"],
                font=(FONT_MONO, 8, "bold"),
            )

        # Time ticks along ruler.
        tick_count = max(2, min(8, w // 110))
        for i in range(tick_count + 1):
            frac = i / tick_count
            x = frac * w
            sec = frac * self._duration
            anchor = "w" if i == 0 else ("e" if i == tick_count else "center")
            pad = 4 if i == 0 else (-4 if i == tick_count else 0)
            self.create_text(
                x + pad,
                wave_h + 10,
                text=f"{sec:.1f}s",
                fill=COLORS["text_muted"],
                font=(FONT_MONO, 8),
                anchor=anchor,
            )
