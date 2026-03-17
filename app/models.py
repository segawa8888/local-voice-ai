"""
Pydantic モデル — API リクエスト/レスポンスのスキーマ
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel


# =============================================================================
# API Request Models
# =============================================================================
class TalkTextRequest(BaseModel):
    text: str
    return_audio: bool = False
    speaker: Optional[int] = None


# =============================================================================
# Pipeline Timings (パフォーマンス計測)
# =============================================================================
@dataclass
class PipelineTimings:
    """各処理ステップの所要時間"""
    ffmpeg_sec: float = 0.0
    stt_sec: float = 0.0
    llm_sec: float = 0.0
    tts_sec: float = 0.0

    @property
    def total_sec(self) -> float:
        return self.ffmpeg_sec + self.stt_sec + self.llm_sec + self.tts_sec

    def to_dict(self) -> dict:
        return {
            "ffmpeg_sec": round(self.ffmpeg_sec, 3),
            "stt_sec": round(self.stt_sec, 3),
            "llm_sec": round(self.llm_sec, 3),
            "tts_sec": round(self.tts_sec, 3),
            "total_sec": round(self.total_sec, 3),
        }
