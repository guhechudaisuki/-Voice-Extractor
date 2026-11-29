"""Obsidian Studio dark design tokens and Windows native polish for Desktop UI."""
from __future__ import annotations

import ctypes
import sys
import tkinter as tk
from tkinter import ttk


COLORS = {
    "bg": "#0B0F1A",
    "surface": "#121828",
    "elevated": "#1A2338",
    "hover": "#23314F",
    "border": "#24324D",
    "border_strong": "#33486E",
    "text": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "accent": "#3B82F6",
    "accent_hover": "#60A5FA",
    "accent_pressed": "#2563EB",
    "accent_soft": "#172554",
    "emerald_bg": "#0D2B22",
    "emerald_hover": "#133E31",
    "emerald_fg": "#34D399",
    "emerald_border": "#10B981",
    "rose_bg": "#2E131D",
    "rose_hover": "#451B2B",
    "rose_fg": "#FB7185",
    "rose_border": "#F43F5E",
    "amber_bg": "#2E220F",
    "amber_hover": "#453315",
    "amber_fg": "#FBBF24",
    "amber_border": "#F59E0B",
    "violet_bg": "#211636",
    "violet_hover": "#312052",
    "violet_fg": "#A78BFA",
    "violet_border": "#8B5CF6",
    "cyan_bg": "#0E2633",
    "cyan_hover": "#15394D",
    "cyan_fg": "#38BDF8",
    "cyan_border": "#06B6D4",
    "slate_bg": "#1A2234",
    "slate_hover": "#243049",
    "slate_fg": "#94A3B8",
    "slate_border": "#475569",
    "console_bg": "#080C15",
    "console_fg": "#CBD5E1",
}

FONT_UI = "Microsoft YaHei UI"
FONT_MONO = "Cascadia Mono"


def enable_windows_dpi_awareness() -> None:
    """Enable crisp Per-Monitor / System High-DPI rendering on Windows."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def dpi_scale(window: tk.Misc) -> float:
    """Return display DPI scale factor relative to standard 96 DPI."""
    try:
        return max(1.0, float(window.winfo_fpixels("1i")) / 96.0)
    except Exception:
        return 1.0


def scaled(window: tk.Misc, px: int | float) -> int:
    """Scale a 96-DPI pixel measurement to current display DPI."""
    return max(1, round(float(px) * dpi_scale(window)))


def apply_dark_titlebar(window: tk.Misc) -> None:
    """Apply Windows 10/11 native immersive dark title bar when supported."""
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id()) or window.winfo_id()
        value = ctypes.c_int(1)
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (Win11 / Win10 1903+)
            result = ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attr, ctypes.byref(value), ctypes.sizeof(value)
            )
            if result == 0:
                break
    except Exception:
        pass


def apply_studio_theme(root: tk.Tk) -> ttk.Style:
    """Configure refined Obsidian Studio dark theme for all ttk & tk widgets."""
    c = COLORS
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    root.configure(bg=c["bg"])
    root.option_add("*Listbox.background", c["elevated"])
    root.option_add("*Listbox.foreground", c["text"])
    root.option_add("*Listbox.selectBackground", c["accent"])
    root.option_add("*Listbox.selectForeground", "#FFFFFF")
    root.option_add("*Listbox.highlightThickness", 1)
    root.option_add("*Listbox.highlightBackground", c["border"])
    root.option_add("*Listbox.highlightColor", c["accent"])
    root.option_add("*TCombobox*Listbox.background", c["elevated"])
    root.option_add("*TCombobox*Listbox.foreground", c["text"])
    root.option_add("*TCombobox*Listbox.selectBackground", c["accent"])
    root.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")

    style.configure(
        ".",
        background=c["bg"],
        foreground=c["text"],
        fieldbackground=c["elevated"],
        bordercolor=c["border"],
        darkcolor=c["border"],
        lightcolor=c["border"],
        troughcolor=c["surface"],
        font=(FONT_UI, 9),
    )
    style.configure("TFrame", background=c["bg"])
    style.configure("Card.TFrame", background=c["surface"])
    style.configure("Elevated.TFrame", background=c["elevated"])

    style.configure("TLabel", background=c["bg"], foreground=c["text"], font=(FONT_UI, 9))
    style.configure("Title.TLabel", background=c["bg"], foreground=c["text"], font=(FONT_UI, 19, "bold"))
    style.configure("Subtitle.TLabel", background=c["bg"], foreground=c["text_secondary"], font=(FONT_UI, 9))
    style.configure("CardTitle.TLabel", background=c["surface"], foreground=c["text"], font=(FONT_UI, 10, "bold"))
    style.configure("CardText.TLabel", background=c["surface"], foreground=c["text_secondary"], font=(FONT_UI, 9))
    style.configure("CardMuted.TLabel", background=c["surface"], foreground=c["text_muted"], font=(FONT_UI, 8))
    style.configure("Mono.TLabel", background=c["surface"], foreground=c["text_secondary"], font=(FONT_MONO, 9))

    style.configure(
        "TLabelframe",
        background=c["surface"],
        bordercolor=c["border"],
        borderwidth=1,
        relief="solid",
    )
    style.configure(
        "TLabelframe.Label",
        background=c["surface"],
        foreground=c["text_secondary"],
        font=(FONT_UI, 9, "bold"),
    )

    style.configure(
        "TNotebook",
        background=c["bg"],
        borderwidth=0,
        tabmargins=(0, 0, 0, 8),
    )
    style.configure(
        "TNotebook.Tab",
        padding=(20, 9),
        background=c["surface"],
        foreground=c["text_secondary"],
        borderwidth=0,
        font=(FONT_UI, 10, "bold"),
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", c["accent"]), ("active", c["hover"])],
        foreground=[("selected", "#FFFFFF"), ("active", c["text"])],
    )

    for control in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(
            control,
            fieldbackground=c["elevated"],
            background=c["elevated"],
            foreground=c["text"],
            insertcolor=c["text"],
            arrowcolor=c["text_secondary"],
            bordercolor=c["border"],
            padding=(8, 5),
        )
        style.map(
            control,
            fieldbackground=[("readonly", c["elevated"]), ("disabled", c["surface"])],
            foreground=[("readonly", c["text"]), ("disabled", c["text_muted"])],
            bordercolor=[("focus", c["accent"])],
        )

    style.configure(
        "TButton",
        font=(FONT_UI, 9),
        background=c["elevated"],
        foreground=c["text"],
        bordercolor=c["border"],
        padding=(12, 6),
        relief="flat",
    )
    style.map(
        "TButton",
        background=[("active", c["hover"]), ("pressed", c["border_strong"]), ("disabled", c["surface"])],
        foreground=[("disabled", c["text_muted"])],
    )

    style.configure(
        "Accent.TButton",
        font=(FONT_UI, 10, "bold"),
        foreground="#FFFFFF",
        background=c["accent"],
        borderwidth=0,
        padding=(18, 8),
    )
    style.map(
        "Accent.TButton",
        background=[("active", c["accent_hover"]), ("pressed", c["accent_pressed"]), ("disabled", "#1E2D4A")],
        foreground=[("disabled", c["text_muted"])],
    )

    style.configure(
        "Success.TButton",
        font=(FONT_UI, 9, "bold"),
        foreground="#FFFFFF",
        background="#059669",
        borderwidth=0,
        padding=(14, 7),
    )
    style.map(
        "Success.TButton",
        background=[("active", "#10B981"), ("disabled", "#1B332C")],
        foreground=[("disabled", c["text_muted"])],
    )

    style.configure(
        "Danger.TButton",
        font=(FONT_UI, 9, "bold"),
        foreground=c["rose_fg"],
        background=c["rose_bg"],
        bordercolor=c["rose_border"],
        padding=(12, 6),
    )
    style.map(
        "Danger.TButton",
        background=[("active", c["rose_hover"]), ("disabled", c["surface"])],
        foreground=[("disabled", c["text_muted"])],
    )

    style.configure(
        "TCheckbutton",
        background=c["surface"],
        foreground=c["text"],
        font=(FONT_UI, 9),
        indicatorbackground=c["elevated"],
        indicatorforeground=c["accent"],
    )
    style.map(
        "TCheckbutton",
        background=[("active", c["surface"])],
        foreground=[("disabled", c["text_muted"])],
    )

    style.configure(
        "Treeview",
        background=c["surface"],
        fieldbackground=c["surface"],
        foreground=c["text"],
        bordercolor=c["border"],
        font=(FONT_UI, 9),
        rowheight=scaled(root, 30),
    )
    style.configure(
        "Treeview.Heading",
        background=c["elevated"],
        foreground=c["text_secondary"],
        font=(FONT_UI, 9, "bold"),
        borderwidth=0,
        padding=(8, 6),
    )
    style.map(
        "Treeview.Heading",
        background=[("active", c["hover"])],
    )
    style.map(
        "Treeview",
        background=[("selected", "#1E3A5F")],
        foreground=[("selected", "#FFFFFF")],
    )

    style.configure(
        "Horizontal.TProgressbar",
        troughcolor=c["elevated"],
        background=c["accent"],
        lightcolor=c["accent"],
        darkcolor=c["accent"],
        bordercolor=c["elevated"],
        thickness=scaled(root, 10),
    )
    style.configure(
        "Vertical.TScrollbar",
        background=c["elevated"],
        troughcolor=c["surface"],
        arrowcolor=c["text_secondary"],
        bordercolor=c["surface"],
    )
    style.map("Vertical.TScrollbar", background=[("active", c["hover"])])
    style.configure("TPanedwindow", background=c["bg"])
    style.configure("Sash", sashthickness=scaled(root, 6), sashrelief="flat")
    return style
