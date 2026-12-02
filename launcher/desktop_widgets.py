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


def _decode_pcm_peaks(handle: wave.Wave_read, start_frame: int, frame_count: int, rate: int,
                      channels: int, width: int, bins: int = 240) -> tuple[list[float], float]:
    """Decode PCM WAV peak buckets over [start_frame, start_frame + frame_count) using pure stdlib."""
    if rate <= 0 or frame_count <= 0 or channels <= 0 or width not in (1, 2, 3, 4):
        return [], 0.0
    duration = frame_count / rate
    bins = max(24, min(bins, frame_count))
    frames_per_bin = max(1, frame_count // bins)
    stride = max(1, frames_per_bin // 80)
    scale = float((1 << (8 * width - 1)) if width > 1 else 128)
    handle.setpos(max(0, start_frame))
    peaks: list[float] = []
    remaining = frame_count
    frame_bytes = channels * width
    for _ in range(bins):
        take = min(frames_per_bin, remaining)
        if take <= 0:
            break
        raw = handle.readframes(take)
        remaining -= take
        if not raw:
            break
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


def _read_wav_peaks(path: Path, bins: int = 240) -> tuple[list[float], float]:
    """Read PCM WAV amplitude peaks using pure stdlib (zero numpy required)."""
    with wave.open(str(path), "rb") as handle:
        return _decode_pcm_peaks(
            handle, 0, handle.getnframes(),
            handle.getframerate(), handle.getnchannels(), handle.getsampwidth(), bins=bins,
        )


def _read_wav_slice_peaks(path: Path, start_sec: float, end_sec: float, bins: int = 260) -> tuple[list[float], float]:
    """Read PCM WAV amplitude peaks over [start_sec, end_sec] for ±0.8s reversible context viewing."""
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        total = handle.getnframes()
        f0 = max(0, min(total, round(float(start_sec) * rate)))
        f1 = max(f0, min(total, round(float(end_sec) * rate)))
        return _decode_pcm_peaks(
            handle, f0, f1 - f0,
            rate, handle.getnchannels(), handle.getsampwidth(), bins=bins,
        )


class WaveformCanvas(tk.Canvas):
    """Interactive studio waveform viewer with playhead, click-to-seek, ±0.8s handles, and contamination marking."""

    def __init__(
        self,
        parent,
        *,
        on_intervals_changed=None,
        on_seek=None,
        on_boundary_changed=None,
        height: int = 104,
    ) -> None:
        super().__init__(
            parent,
            height=height,
            bg=COLORS["console_bg"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            cursor="crosshair",
        )
        self.on_intervals_changed = on_intervals_changed
        self.on_seek = on_seek
        self.on_boundary_changed = on_boundary_changed
        self._peaks: list[float] = []
        self._duration: float = 0.0
        self._pad_left: float = 0.0
        self._pad_right: float = 0.0
        self._left_delta: float = 0.0
        self._right_delta: float = 0.0
        self._intervals: list[list[float]] = []
        self._drag_mode: str | None = None
        self._drag_start_x: float | None = None
        self._drag_cur_x: float | None = None
        self._play_started: float = 0.0
        self._play_duration: float = 0.0
        self._play_offset: float = 0.0
        self._play_speed: float = 1.0
        self._play_segments: list[tuple[float, float]] = []
        self._play_gap: float = 0.15
        self._play_after_id: str | None = None

        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<Button-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Button-3>", self._on_right_click)

    def _window_bounds(self) -> tuple[float, float, float]:
        win_start = -self._pad_left
        win_end = self._duration + self._pad_right
        return win_start, win_end, max(1e-6, win_end - win_start)

    def load_audio(
        self,
        path: Path | None,
        duration_hint: float = 0.0,
        intervals=None,
        *,
        context_source: Path | None = None,
        core_start: float = 0.0,
        core_end: float | None = None,
        pad_left: float = 0.0,
        pad_right: float = 0.0,
        left_delta: float = 0.0,
        right_delta: float = 0.0,
    ) -> None:
        self.stop_playhead()
        self._intervals = [list(pair) for pair in (intervals or ())]
        self._peaks = []
        self._duration = max(0.0, float(duration_hint or 0.0))
        self._pad_left = 0.0
        self._pad_right = 0.0
        self._left_delta = 0.0
        self._right_delta = 0.0

        loaded_context = False
        if context_source is not None and Path(context_source).is_file() and (pad_left > 0.0 or pad_right > 0.0):
            try:
                with wave.open(str(context_source), "rb") as stem_w:
                    stem_dur = stem_w.getnframes() / max(1, stem_w.getframerate())
                c_start = max(0.0, float(core_start))
                c_end = min(stem_dur, float(core_end if core_end is not None else c_start + self._duration))
                if c_end > c_start + 0.1:
                    eff_pad_l = min(float(pad_left), c_start)
                    eff_pad_r = min(float(pad_right), max(0.0, stem_dur - c_end))
                    peaks, _ = _read_wav_slice_peaks(
                        Path(context_source), c_start - eff_pad_l, c_end + eff_pad_r, bins=260
                    )
                    if peaks:
                        self._peaks = peaks
                        self._duration = c_end - c_start
                        self._pad_left = eff_pad_l
                        self._pad_right = eff_pad_r
                        self._left_delta = max(-eff_pad_l, float(left_delta))
                        self._right_delta = min(eff_pad_r, float(right_delta))
                        loaded_context = True
            except (OSError, EOFError, wave.Error, struct.error):
                loaded_context = False

        if not loaded_context and path is not None and path.is_file():
            try:
                peaks, dur = _read_wav_peaks(path, bins=260)
                self._peaks = peaks
                if dur > 0:
                    self._duration = dur
                self._left_delta = max(0.0, float(left_delta))
                self._right_delta = min(0.0, float(right_delta))
            except (OSError, EOFError, wave.Error, struct.error):
                self._peaks = []
        self.redraw()

    def set_boundary_deltas(self, left_delta: float, right_delta: float) -> None:
        self._left_delta = max(-self._pad_left, float(left_delta))
        self._right_delta = min(self._pad_right, float(right_delta))
        if self._duration + self._right_delta - self._left_delta < 0.35:
            self._left_delta = 0.0
            self._right_delta = 0.0
        self.redraw()

    def set_intervals(self, intervals: list[list[float]]) -> None:
        self._intervals = [list(pair) for pair in intervals]
        self.redraw()

    def start_playhead(
        self,
        duration: float | None = None,
        keep_segments: list[tuple[float, float]] | list[list[float]] | None = None,
        gap: float = 0.15,
        *,
        offset: float = 0.0,
        speed: float = 1.0,
    ) -> None:
        self.stop_playhead()
        dur = float(duration if duration is not None else max(0.1, (self._duration + self._right_delta - self._left_delta - offset) / max(0.5, float(speed))))
        if dur <= 0:
            return
        self._play_segments = [
            (float(a), float(b))
            for a, b in (keep_segments or ())
            if float(b) > float(a)
        ]
        self._play_gap = max(0.0, float(gap))
        self._play_offset = max(0.0, float(offset))
        self._play_speed = max(0.5, float(speed or 1.0))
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
        self._play_offset = 0.0
        self._play_speed = 1.0
        self._play_segments = []
        self.delete("playhead")

    def _elapsed_to_waveform_sec(self, elapsed: float) -> float:
        scaled_elapsed = elapsed * self._play_speed
        if not self._play_segments:
            return self._left_delta + self._play_offset + scaled_elapsed
        cursor = scaled_elapsed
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
        x = self._sec_to_x(sec)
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
        win_start, win_end, span = self._window_bounds()
        return max(win_start, min(win_end, win_start + (x / w) * span))

    def _sec_to_x(self, sec: float) -> float:
        w = max(1, self.winfo_width())
        win_start, win_end, span = self._window_bounds()
        if span <= 0:
            return 0.0
        return max(0.0, min(float(w), ((sec - win_start) / span) * w))

    def _on_press(self, event) -> None:
        if self._duration <= 0:
            return
        ex = float(event.x)
        lx = self._sec_to_x(self._left_delta)
        rx = self._sec_to_x(self._duration + self._right_delta)
        if self.on_boundary_changed is not None:
            if abs(ex - lx) <= 8.0 and (rx - lx) > 20.0:
                self._drag_mode = "left_handle"
                self._drag_start_x = ex
                self._drag_cur_x = ex
                return
            if abs(ex - rx) <= 8.0 and (rx - lx) > 20.0:
                self._drag_mode = "right_handle"
                self._drag_start_x = ex
                self._drag_cur_x = ex
                return
        self._drag_mode = "mark"
        self._drag_start_x = ex
        self._drag_cur_x = ex

    def _on_drag(self, event) -> None:
        if self._drag_start_x is None or self._duration <= 0:
            return
        ex = float(event.x)
        self._drag_cur_x = ex
        if self._drag_mode == "left_handle":
            sec = self._x_to_sec(ex)
            max_left = (self._duration + self._right_delta) - 0.35
            self._left_delta = max(-self._pad_left, min(max_left, sec))
            self.redraw()
            return
        if self._drag_mode == "right_handle":
            sec = self._x_to_sec(ex)
            min_right = -(self._duration - self._left_delta - 0.35)
            self._right_delta = max(min_right, min(self._pad_right, sec - self._duration))
            self.redraw()
            return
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
        mode = self._drag_mode
        x0, x1 = self._drag_start_x, float(event.x)
        self._drag_mode = None
        self._drag_start_x = None
        self._drag_cur_x = None
        self.delete("drag_overlay")
        if mode in {"left_handle", "right_handle"}:
            self.redraw()
            if self.on_boundary_changed is not None:
                self.on_boundary_changed(round(self._left_delta, 3), round(self._right_delta, 3))
            return
        if abs(x1 - x0) < 6:
            if self.on_seek is not None:
                clicked = self._x_to_sec(x1)
                active_a = self._left_delta
                active_b = self._duration + self._right_delta
                if active_a <= clicked <= active_b:
                    self.on_seek(max(0.0, clicked - active_a))
            return
        start = round(max(0.0, min(self._duration, self._x_to_sec(min(x0, x1)))), 2)
        end = round(max(0.0, min(self._duration, self._x_to_sec(max(x0, x1)))), 2)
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
                text="选择片段后自动显示波形 · 点击跳转 · 拖左右端杆可微调首尾 · 拖中间可标混入",
                fill=COLORS["text_muted"],
                font=(FONT_UI, 9),
            )
            return

        win_start, win_end, win_span = self._window_bounds()
        active_a = self._left_delta
        active_b = self._duration + self._right_delta
        ax0, ax1 = self._sec_to_x(active_a), self._sec_to_x(active_b)

        # Dimmed outside context zones when padded/trimmed
        if ax0 > 1.0:
            self.create_rectangle(0, 0, ax0, wave_h, fill="#0B1220", outline="")
        if ax1 < w - 1.0:
            self.create_rectangle(ax1, 0, w, wave_h, fill="#0B1220", outline="")

        # Draw marked contamination intervals as shaded bands.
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
            sec = win_start + (i / max(1, n)) * win_span
            outside = sec < active_a or sec > active_b
            tainted = (not outside) and any(a <= sec <= b for a, b in self._intervals)
            fill = "#475569" if outside else (COLORS["rose_fg"] if tainted else "#38BDF8")
            self.create_line(x, mid - amp, x, mid + amp, fill=fill, width=bar_w)

        # Boundary handles (draggable when on_boundary_changed is wired)
        if self.on_boundary_changed is not None:
            for hx, tag_txt in ((ax0, "◀"), (ax1, "▶")):
                self.create_line(hx, 0, hx, wave_h, fill=COLORS["emerald_fg"], width=2)
                self.create_text(
                    min(w - 8, max(8, hx + (6 if tag_txt == "◀" else -6))),
                    10,
                    text=tag_txt,
                    fill=COLORS["emerald_fg"],
                    font=(FONT_UI, 8, "bold"),
                )

        # Active drag selection overlay.
        if self._drag_mode == "mark" and self._drag_start_x is not None and self._drag_cur_x is not None:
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
            sec = win_start + frac * win_span
            anchor = "w" if i == 0 else ("e" if i == tick_count else "center")
            pad = 4 if i == 0 else (-4 if i == tick_count else 0)
            self.create_text(
                x + pad,
                wave_h + 10,
                text=f"{sec:+.1f}s" if (self._pad_left > 0 or self._pad_right > 0) else f"{sec:.1f}s",
                fill=COLORS["text_muted"],
                font=(FONT_MONO, 8),
                anchor=anchor,
            )
