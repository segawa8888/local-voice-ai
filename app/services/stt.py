"""
STT (Speech-to-Text) サービス — faster-whisper ラッパー

責務:
- Whisperモデルのライフサイクル管理（1回ロード）
- wav → テキスト変換
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

from app.config import WhisperConfig


class STTService(Protocol):
    """STTサービスのインターフェース"""
    def transcribe(self, wav_path: str, language: str = "ja") -> STTResult: ...


@dataclass
class STTResult:
    text: str
    elapsed_sec: float


class WhisperSTT:
    """faster-whisper を使った音声認識サービス"""

    def __init__(self, config: WhisperConfig) -> None:
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            config.model,
            device=config.device,
            compute_type=config.compute_type,
        )

    def transcribe(self, wav_path: str, language: str = "ja") -> STTResult:
        t0 = time.time()
        segments, _info = self._model.transcribe(
            wav_path,
            language=language,
            vad_filter=True,   # 無音スキップで高速化
            beam_size=1,       # 速度優先
        )
        text = "".join(seg.text for seg in segments).strip()
        elapsed = time.time() - t0
        return STTResult(text=text, elapsed_sec=elapsed)
