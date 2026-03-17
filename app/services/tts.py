"""
TTS (Text-to-Speech) サービス — VOICEVOX APIラッパー

責務:
- VOICEVOX Engine へのリクエスト (audio_query → synthesis)
- タイミング計測
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import requests

from app.config import VoicevoxConfig


class TTSService(Protocol):
    """TTSサービスのインターフェース"""
    def synthesize(self, text: str, speaker: int) -> TTSResult: ...


@dataclass
class TTSResult:
    wav_bytes: bytes
    elapsed_sec: float


class VoicevoxTTS:
    """VOICEVOX Engine を使った音声合成サービス"""

    def __init__(self, config: VoicevoxConfig) -> None:
        self._config = config
        self._session = requests.Session()

    def synthesize(self, text: str, speaker: int | None = None) -> TTSResult:
        """テキスト → WAVバイト列"""
        speaker = speaker if speaker is not None else self._config.speaker
        t0 = time.time()

        # 1) audio_query
        q = self._session.post(
            f"{self._config.host}/audio_query",
            params={"text": text, "speaker": speaker},
            timeout=30,
        )
        q.raise_for_status()

        # 2) synthesis
        s = self._session.post(
            f"{self._config.host}/synthesis",
            params={"speaker": speaker},
            data=q.content,
            headers={"Content-Type": "application/json"},
            timeout=60,
        )
        s.raise_for_status()

        return TTSResult(
            wav_bytes=s.content,
            elapsed_sec=time.time() - t0,
        )

    def is_healthy(self) -> bool:
        """VOICEVOX Engineの疎通確認"""
        try:
            r = self._session.get(
                f"{self._config.host}/version", timeout=5
            )
            return r.status_code == 200
        except requests.RequestException:
            return False
