from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
import time
from typing import Any
import uuid


def new_batch_id(reserved: str | None = None) -> str:
    if reserved is None:
        return time.strftime("%Y%m%d_%H%M%S") + "_batch_" + uuid.uuid4().hex[:6]
    if not re.fullmatch(r"[0-9]{8}_[0-9]{6}_batch_[0-9a-f]{6}", reserved):
        raise ValueError("批次编号无效")
    return reserved


@dataclass(frozen=True)
class TimeSpan:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class CandidateSentence:
    start: float
    end: float
    whisper_text: str
    language: str = "auto"
    text: str = ""
    speaker_score: float = 0.0
    window_min_score: float = 0.0
    window_p20_score: float = 0.0
    speaker_vote_ratio: float = 0.0
    window_vote_ratio: float = 0.0
    speaker_threshold: float = 0.0
    overlap_score: float = 0.0
    singing_score: float = 0.0
    speech_score: float = 0.0
    accepted: bool = False
    reject_reason: str = ""
    audio_file: str = ""
    text_file: str = ""
    video_file: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineResult:
    job_id: str
    output_dir: Path
    archive_path: Path
    accepted: list[CandidateSentence]
    rejected: list[CandidateSentence]
    manifest_path: Path
    transcript_path: Path


@dataclass(frozen=True)
class TargetRoleSpec:
    name: str
    references: tuple[Path, ...]


@dataclass
class BatchPipelineResult:
    batch_id: str
    output_dir: Path
    archive_path: Path
    results: list[PipelineResult]
    manifest_path: Path
    transcript_path: Path
    speakers: tuple[dict[str, Any], ...] = ()
    mode: str = "single"

    @property
    def accepted(self) -> list[CandidateSentence]:
        return [sentence for result in self.results for sentence in result.accepted]

    @property
    def rejected(self) -> list[CandidateSentence]:
        return [sentence for result in self.results for sentence in result.rejected]
