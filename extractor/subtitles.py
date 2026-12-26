"""Subtitle timing, dialogue boundaries, and conservative text recovery."""

from __future__ import annotations

import re
import sys
from bisect import bisect_left
from dataclasses import asdict, dataclass, field, replace
from html import unescape
from pathlib import Path
from statistics import median
from typing import Sequence

from .types import TimeSpan


SUBTITLE_SUFFIXES = {".ass", ".ssa", ".srt", ".vtt"}
_LYRICS_STYLE_RE = re.compile(
    r"(?:oped|karaoke|lyrics|song|insert|歌词|歌詞|歌曲|片头|片尾|插曲"
    r"|(?:^|[-_\s])(?:op|ed)\d*(?:$|[-_\s]|(?:jp|jpn|cn|ch|chs|cht|sc|tc|zh|en|romaji)\b)"
    r"|(?:^|[-_\s])in\d*[-_](?:jp|jpn|cn|ch|chs|cht|sc|tc|zh|en|romaji)\b)",
    re.I,
)


def validate_subtitle_bindings(targets, bindings) -> dict[Path, Path]:
    """Validate the whole batch before any source starts expensive processing."""
    target_paths = {Path(target).resolve() for target in targets}
    result = {}
    for target, subtitle in (bindings or {}).items():
        target_path, subtitle_path = Path(target).resolve(), Path(subtitle).resolve()
        if target_path not in target_paths:
            raise ValueError(f"字幕绑定的目标不在本批次中：{target_path.name}")
        read_subtitles(subtitle_path)
        result[target_path] = subtitle_path
    return result


@dataclass(frozen=True)
class SubtitleCue:
    index: int
    start: float
    end: float
    text: str
    kind: str = "speech"
    # ASS/SSA 的 Actor（角色名）字段。多数字幕组留空；带角色名的字幕
    # 可直接辅助锁定目标/排除角色的正文区间。
    actor: str = ""
    translation: str = ""


def read_subtitles(path: Path) -> list[SubtitleCue]:
    if path.suffix.lower() not in SUBTITLE_SUFFIXES:
        raise ValueError("字幕仅支持 ASS、SSA、SRT、VTT")
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("字幕文件超过 16 MB")
    # The parser ships with the application; no model/runtime download is needed.
    vendor_dirs = [Path(__file__).resolve().parents[1] / "vendor"]
    if getattr(sys, "frozen", False):
        vendor_dirs.append(Path(sys.executable).resolve().parent / "resource" / "vendor")
    for vendor_dir in vendor_dirs:
        vendor = str(vendor_dir)
        if vendor not in sys.path and vendor_dir.is_dir():
            sys.path.insert(0, vendor)
    import pysubs2

    content = path.read_bytes()
    encodings = ("utf-16",) if content[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "gb18030")
    for encoding in encodings:
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("无法识别字幕编码，请使用 UTF-8 字幕")
    parsed = pysubs2.SSAFile.from_string(text, format_=path.suffix.lower().lstrip(".").replace("ssa", "ass"))
    cues = []
    seen = set()
    for index, event in enumerate(parsed, 1):
        if event.is_comment or event.is_drawing or event.end <= event.start:
            continue
        plain = event.plaintext.strip()
        if not plain:
            continue
        kind = "speech"
        if _LYRICS_STYLE_RE.search(event.style) or re.search(r"\\[kK](?:f|o)?\d", event.text):
            kind = "lyrics"
        elif re.search(r"\\(?:pos|move)\(", event.text) or re.search(r"(?:sign|title|staff|注释|招牌)", event.style, re.I):
            kind = "screen_text"
        actor = str(getattr(event, "name", "") or "").strip()
        key = (event.start, event.end, kind, plain, actor)
        if key in seen:
            continue
        seen.add(key)
        cues.append(SubtitleCue(index, event.start / 1000, event.end / 1000, plain, kind, actor))
    folded: list[SubtitleCue] = []
    for cue in sorted(cues, key=lambda cue: (cue.start, cue.end)):
        # Fold translations, while preserving simultaneous dialogue by different speakers.
        if (folded and cue.kind == "speech" and folded[-1].kind == "speech"
                and abs(cue.start - folded[-1].start) <= 0.15
                and abs(cue.end - folded[-1].end) <= 0.15
                and _parallel_caption(folded[-1], cue)):
            previous = folded[-1]
            if _has_kana(cue.text) and not _has_kana(previous.text):
                folded[-1] = replace(previous, text=cue.text, translation=previous.text)
            else:
                folded[-1] = replace(previous, translation=cue.text)
            continue
        folded.append(cue)
    if not folded:
        raise ValueError("字幕中没有有效的时间轴条目")
    return folded


def _has_kana(text: str) -> bool:
    return bool(re.search(r"[\u3040-\u30ff]", str(text or "")))


def _parallel_caption(left: SubtitleCue, right: SubtitleCue) -> bool:
    if left.actor and right.actor and left.actor != right.actor:
        return False
    if re.sub(r"\s+", "", left.text) == re.sub(r"\s+", "", right.text):
        return True
    if _has_kana(left.text) == _has_kana(right.text):
        return False
    translation = right.text if _has_kana(left.text) else left.text
    return bool(re.search(r"[\u4e00-\u9fff]", translation))


def format_cue_for_llm(cue: SubtitleCue) -> str:
    lines = [*cue.text.splitlines(), *cue.translation.splitlines()]
    return " / ".join(dict.fromkeys(text for line in lines if (text := clean_dialogue_text(line))))


def clean_dialogue_text(text: str) -> str:
    """Remove presentation markup and decline cues containing multiple speakers."""
    text = unescape(re.sub(r"<[^>]+>|\{[^}]*\}", "", str(text or "")))
    text = text.replace(r"\N", "\n").replace(r"\n", "\n").replace(r"\h", " ")
    if re.search(r"[♪♫♬]", text):
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if sum(bool(re.match(r"^[-–—]\s*\S", line)) for line in lines) > 1:
        return ""
    speakers = re.findall(r"^(?:[-–—]\s*)?([^:：\n]{1,24})[:：]", text, re.M)
    if len(set(speakers)) > 1:
        return ""
    labels = [
        match.group(1) for line in lines
        if (match := re.match(r"^[（(【\[]([^）)】\]]{1,24})[）)】\]]\s*\S", line))
    ]
    if len(set(labels)) > 1:
        return ""
    if any(_has_kana(line) for line in lines) and any(
        not _has_kana(line) and re.search(r"[\u4e00-\u9fff]", line) for line in lines
    ):
        lines = [line for line in lines if _has_kana(line)]
    cleaned = []
    for line in lines:
        line = re.sub(r"^[-–—]\s*", "", line)
        line = re.sub(r"^[^:：]{1,24}[:：]\s*", "", line)
        line = re.sub(r"^[（(【\[][^）)】\]]{1,24}[）)】\]]\s*", "", line)
        if line.strip():
            cleaned.append(line.strip())
    separator = "" if any(_has_kana(line) for line in cleaned) else " "
    result = re.sub(r"\s+", " ", separator.join(cleaned)).strip()
    return result if re.search(r"[^\W\d_]", result) else ""


def discover_subtitles_for_target(target: Path) -> list[Path]:
    """按自动匹配优先级列出目标媒体同目录下的同名或同前缀字幕。

    精确前缀匹配（xxx.mkv -> xxx.ass / xxx.JPSC.ass / xxx.sc.ass / xxx.srt）；
    优先 .ass/.ssa，其次含 jp/ja 的原文字幕，再按文件名长度取最短。
    """
    target = Path(target)
    parent = target.parent
    if not parent.is_dir():
        return []
    stem = target.stem.casefold()
    candidates = [
        p for p in parent.iterdir()
        if p.is_file() and p.suffix.lower() in SUBTITLE_SUFFIXES
        and (p.stem.casefold() == stem or p.stem.casefold().startswith(stem + "."))
    ]
    candidates.sort(key=lambda p: (
        0 if p.suffix.lower() in {".ass", ".ssa"} else 1,
        0 if re.search(r"jp|ja", p.name, re.I) else 1,
        len(p.name),
        p.name.casefold(),
    ))
    return candidates


def discover_subtitle_for_target(target: Path) -> Path | None:
    candidates = discover_subtitles_for_target(target)
    return candidates[0] if candidates else None


def _nearest(values: Sequence[float], value: float) -> float:
    index = bisect_left(values, value)
    return min(values[max(0, index - 1):index + 1], key=lambda item: abs(item - value))


def _intersection(left: TimeSpan, right: TimeSpan) -> float:
    return max(0.0, min(left.end, right.end) - max(left.start, right.start))


@dataclass
class SubtitleGuide:
    cues: list[SubtitleCue]
    filename: str
    offset: float = 0.0
    aligned: bool = False
    anchors: list[tuple[float, float]] = field(default_factory=list)
    report: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "SubtitleGuide":
        cues = read_subtitles(path)
        return cls(cues, path.name, report={
            "file": path.name,
            "cue_count": len(cues),
            "lyrics_hints": sum(cue.kind == "lyrics" for cue in cues),
            "screen_text_hints": sum(cue.kind == "screen_text" for cue in cues),
            "actor_cues": sum(1 for cue in cues if cue.actor),
            "actors": sorted({cue.actor for cue in cues if cue.actor}),
            "overlapping_speech_pairs": sum(
                1 for left, right in zip(cues, cues[1:])
                if left.kind == "speech" and right.kind == "speech"
                and min(left.end, right.end) - max(left.start, right.start) >= 0.25),
            "text_used_for_stt": False,
        })

    def overlapping_speech_spans(self, minimum: float = 0.25) -> list[TimeSpan]:
        """Return simultaneous dialogue intervals, including nested cues."""
        speech = sorted(
            (cue for cue in self.cues if cue.kind == "speech"),
            key=lambda cue: (cue.start, cue.end))
        spans: list[TimeSpan] = []
        active: list[SubtitleCue] = []
        intersections = []
        for right in speech:
            active = [left for left in active if left.end > right.start]
            for left in active:
                if (abs(right.start - left.start) <= 0.18
                        and abs(right.end - left.end) <= 0.18
                        and _parallel_caption(left, right)):
                    continue
                left_span = self.cue_span(left) if self.aligned else TimeSpan(left.start, left.end)
                right_span = self.cue_span(right) if self.aligned else TimeSpan(right.start, right.end)
                if left_span is not None and right_span is not None:
                    start = max(left_span.start, right_span.start)
                    end = min(left_span.end, right_span.end)
                    if end - start >= minimum:
                        intersections.append(TimeSpan(start, end))
            active.append(right)
        for interval in sorted(intersections, key=lambda part: (part.start, part.end)):
            start, end = interval.start, interval.end
            if end - start < minimum:
                continue
            if spans and start <= spans[-1].end:
                spans[-1] = TimeSpan(spans[-1].start, max(spans[-1].end, end))
            else:
                spans.append(TimeSpan(start, end))
        return spans

    def calibrate(self, speech: Sequence[TimeSpan]) -> None:
        """Estimate one offset from paired onset/offset anchors, not nearest silence alone."""
        self.aligned = False
        self.anchors = []
        starts = sorted(span.start for span in speech)
        ends = sorted(span.end for span in speech)
        cues = [cue for cue in self.cues if cue.kind == "speech" and 0.6 <= cue.end - cue.start <= 12]
        if not starts or len(cues) < 6:
            self.report.update(status="insufficient_anchors", aligned=False)
            return
        def anchors_for(shift):
            pairs = []
            for cue in cues:
                ds = _nearest(starts, cue.start + shift) - cue.start
                de = _nearest(ends, cue.end + shift) - cue.end
                if abs(ds - shift) <= 0.25 and abs(de - shift) <= 0.25 and abs(ds - de) <= 0.30:
                    pairs.append(((cue.start + cue.end) / 2, (ds + de) / 2))
            return pairs

        trials = []
        for step in range(-30, 31):
            shift = step * 0.05
            pairs = anchors_for(shift)
            trials.append((len(pairs), -abs(shift), shift, pairs))
        _, _, shift, pairs = max(trials, key=lambda row: row[:2])
        if pairs:
            shift = median(pair[1] for pair in pairs)
            pairs = [pair for pair in pairs if abs(pair[1] - shift) <= 0.20]
        # VAD often joins several subtitle lines. An absolute cue coverage
        # quota rejects valid timelines; compare against off-time coincidences.
        controls = [len(anchors_for(value)) for value in (-20, -15, -10, -5, 5, 10, 15, 20)]
        chance = median(controls)
        supported = len(pairs) >= max(6, 2 * chance + 3)
        spread = max((pair[0] for pair in pairs), default=0) - min((pair[0] for pair in pairs), default=0)
        self.aligned = supported and spread >= 10
        self.offset = round(shift, 4) if self.aligned else 0.0
        self.anchors = pairs if self.aligned else []
        self.report.update(
            status="aligned" if self.aligned else "timeline_mismatch",
            aligned=self.aligned, offset_seconds=self.offset,
            anchor_count=len(pairs), anchor_fraction=round(len(pairs) / len(cues), 4),
            off_time_anchor_median=chance,
        )

    def cue_span(self, cue: SubtitleCue) -> TimeSpan | None:
        if not self.aligned or cue.kind != "speech":
            return None
        center = (cue.start + cue.end) / 2
        nearby = [shift for time, shift in self.anchors if abs(time - center) <= 45]
        # Do not propagate a global offset across an unsupported edit or drift.
        if len(nearby) >= 2:
            local = median(nearby)
            if abs(local - self.offset) > 0.25:
                return None
            return TimeSpan(max(0.0, cue.start + local), max(0.0, cue.end + local))
        before = [pair for pair in self.anchors if 0 < center - pair[0] <= 120]
        after = [pair for pair in self.anchors if 0 < pair[0] - center <= 120]
        if not before or not after:
            return None
        left_shift = max(before, key=lambda pair: pair[0])[1]
        right_shift = min(after, key=lambda pair: pair[0])[1]
        if (abs(left_shift - self.offset) > 0.15
                or abs(right_shift - self.offset) > 0.15
                or abs(left_shift - right_shift) > 0.15):
            return None
        local = (left_shift + right_shift) / 2
        return TimeSpan(max(0.0, cue.start + local), max(0.0, cue.end + local))

    def lyrics_spans(self, *, merge_gap: float = 0.50, dialogue_guard_seconds: float = 0.15) -> list[TimeSpan]:
        """Return aligned lyrics intervals after protecting any simultaneous dialogue."""
        if not self.aligned:
            return []
        lyrics = []
        for cue in self.cues:
            if cue.kind != "lyrics":
                continue
            center = (cue.start + cue.end) / 2
            nearby = [shift for time, shift in self.anchors if abs(time - center) <= 45]
            local = median(nearby) if len(nearby) >= 2 else self.offset
            shift = local if abs(local - self.offset) <= 0.25 else self.offset
            start, end = max(0.0, cue.start + shift), cue.end + shift
            if end > start:
                lyrics.append(TimeSpan(start, end))
        if not lyrics:
            return []

        merged = []
        for span in sorted(lyrics, key=lambda s: s.start):
            if merged and span.start <= merged[-1].end + merge_gap:
                merged[-1] = TimeSpan(merged[-1].start, max(merged[-1].end, span.end))
            else:
                merged.append(span)

        dialogue = []
        for cue in self.cues:
            if cue.kind == "speech":
                span = self.cue_span(cue) or TimeSpan(max(0.0, cue.start + self.offset), cue.end + self.offset)
                if span.duration > 0:
                    dialogue.append(TimeSpan(span.start - dialogue_guard_seconds, span.end + dialogue_guard_seconds))
        dialogue.sort(key=lambda s: s.start)
        pure = []
        first = 0
        for song in merged:
            cursor = song.start
            while first < len(dialogue) and dialogue[first].end <= cursor:
                first += 1
            for i in range(first, len(dialogue)):
                speech = dialogue[i]
                if speech.start >= song.end:
                    break
                if speech.start - cursor >= 0.20 - 1e-9:
                    pure.append(TimeSpan(cursor, speech.start))
                cursor = max(cursor, speech.end)
                if cursor >= song.end:
                    break
            if song.end - cursor >= 0.20 - 1e-9:
                pure.append(TimeSpan(cursor, song.end))
        return pure

    def cue_indices_for_span(self, span: TimeSpan) -> frozenset[int]:
        """Identify dialogue ownership without treating missing alignment as permission to join."""
        indices = set()
        for cue in self.cues:
            if cue.kind != "speech":
                continue
            aligned = self.cue_span(cue)
            if aligned is None:
                aligned = TimeSpan(max(0.0, cue.start + self.offset), max(0.0, cue.end + self.offset))
            if _intersection(span, aligned) > 0.01:
                indices.add(cue.index)
        return frozenset(indices)

    def crosses_cue_boundary(self, left: TimeSpan, right: TimeSpan) -> bool:
        left_indices = self.cue_indices_for_span(left)
        right_indices = self.cue_indices_for_span(right)
        if left_indices != right_indices or len(left_indices | right_indices) > 1:
            return True
        combined = self.cue_indices_for_span(TimeSpan(min(left.start, right.start), max(left.end, right.end)))
        return combined != left_indices

    def text_fallback(self, span: TimeSpan) -> dict | None:
        """Return one aligned dialogue cue suitable for an already verified speaker span."""
        if span.duration <= 0:
            return None
        matches = []
        for cue in self.cues:
            aligned = self.cue_span(cue)
            if aligned is None or aligned.duration <= 0:
                continue
            overlap = _intersection(span, aligned)
            coverage = overlap / max(span.duration, aligned.duration)
            if coverage < 0.70 or abs(span.duration - aligned.duration) > 0.4 + 1e-6:
                continue
            text = clean_dialogue_text(cue.text)
            if text:
                matches.append({
                    "text": text, "cue_index": cue.index, "coverage": coverage,
                    "aligned_start": aligned.start, "aligned_end": aligned.end,
                })
        if len(matches) != 1:
            return None
        match = matches[0]
        for cue in self.cues:
            if cue.kind != "speech" or cue.index == match["cue_index"]:
                continue
            aligned = self.cue_span(cue)
            if aligned is None:
                aligned = TimeSpan(cue.start + self.offset, cue.end + self.offset)
            if _intersection(span, aligned) > 0.01:
                return None
        return match

    def retry_windows(self, speech: Sequence[TimeSpan], duration: float) -> list[TimeSpan]:
        windows = []
        for cue in self.cues:
            span = self.cue_span(cue)
            if span is None or span.duration > 12 or span.start >= duration:
                continue
            covered = sum(_intersection(span, part) for part in speech)
            if covered >= min(0.35, span.duration * 0.5):
                continue
            window = TimeSpan(max(0.0, span.start - 0.6), min(duration, span.end + 0.6))
            if windows and window.start <= windows[-1].end and window.end - windows[-1].start <= 30:
                windows[-1] = TimeSpan(windows[-1].start, max(windows[-1].end, window.end))
            else:
                windows.append(window)
        return windows

    def groups(self, speech: Sequence[TimeSpan], max_gap: float) -> list[tuple[SubtitleCue, list[TimeSpan]]]:
        """Assign whole VAD islands; never cut a voiced sample at a subtitle timestamp."""
        by_cue: dict[int, list[tuple[int, TimeSpan]]] = {}
        usable = [(cue, self.cue_span(cue)) for cue in self.cues]
        for index, part in enumerate(sorted(speech, key=lambda span: span.start)):
            if part.duration <= 0:
                continue
            choices = []
            for cue, span in usable:
                if span is None or span.start > part.end + 0.45 or span.end < part.start - 0.45:
                    continue
                overlap = _intersection(part, span)
                if overlap >= part.duration * 0.5 and part.start >= span.start - 0.45 and part.end <= span.end + 0.45:
                    choices.append((overlap, cue))
            choices.sort(key=lambda item: item[0], reverse=True)
            if not choices or (len(choices) > 1 and choices[0][0] - choices[1][0] < 0.10):
                continue
            by_cue.setdefault(choices[0][1].index, []).append((index, part))
        groups = []
        for cue in self.cues:
            chunks: list[list[TimeSpan]] = []
            previous_index = -2
            for index, part in by_cue.get(cue.index, []):
                if chunks and index == previous_index + 1 and part.start - chunks[-1][-1].end <= max_gap + 1e-6:
                    chunks[-1].append(part)
                else:
                    chunks.append([part])
                previous_index = index
            groups.extend((cue, chunk) for chunk in chunks)
        return groups

    def annotate(self, candidate) -> None:
        span = TimeSpan(candidate.start, candidate.end)
        matches = []
        for cue in self.cues:
            aligned = self.cue_span(cue)
            if aligned is not None and _intersection(span, aligned) > 0.10:
                matches.append({**asdict(cue), "aligned_start": aligned.start, "aligned_end": aligned.end})
        candidate.diagnostics["subtitle_reference"] = matches
        used = bool(candidate.diagnostics.get("subtitle_text_fallback"))
        candidate.diagnostics["subtitle_text_used_for_stt"] = used
        if used:
            self.report["text_used_for_stt"] = True
