"""
音声ファイル変換・管理サービス

責務:
- ffmpegによる音声フォーマット変換 (webm/mp4/ogg → wav 24kHz mono)
- WAVファイルの一時保存・取得・クリーンアップ
"""

from __future__ import annotations

import subprocess
import uuid
from pathlib import Path
from typing import Dict, Optional


class AudioConversionError(Exception):
    """音声変換の失敗"""
    pass


class AudioNotFoundError(Exception):
    """音声ファイルが見つからない"""
    pass


class AudioService:
    """音声ファイル管理サービス"""

    def __init__(self, audio_dir: Path) -> None:
        self._audio_dir = audio_dir
        self._audio_dir.mkdir(parents=True, exist_ok=True)
        self._store: Dict[str, Path] = {}

    @staticmethod
    def _find_ffmpeg() -> str:
        """ffmpegのフルパスを返す"""
        import shutil
        import os
        # 明示的なパス候補
        candidates = [
            "/usr/local/bin/ffmpeg",
            "/opt/homebrew/bin/ffmpeg",
            "/usr/bin/ffmpeg",
        ]
        for path in candidates:
            if os.path.isfile(path):
                return path
        found = shutil.which("ffmpeg")
        if found:
            return found
        raise AudioConversionError(
            "ffmpeg not found. Install with: brew install ffmpeg"
        )

    def convert_to_wav(self, src_path: str, dst_path: str) -> None:
        """任意の音声フォーマットをWAV (24kHz, mono) に変換"""
        ffmpeg = self._find_ffmpeg()
        cmd = [
            ffmpeg,
            "-y",
            "-i", src_path,
            "-ac", "1",
            "-ar", "24000",
            "-f", "wav",
            dst_path,
        ]
        try:
            subprocess.run(
                cmd, check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            raise AudioConversionError(
                "ffmpeg not found. Install with: brew install ffmpeg"
            )
        except subprocess.CalledProcessError:
            raise AudioConversionError("ffmpeg failed to convert audio")

    def save_wav(self, wav_bytes: bytes) -> str:
        """WAVバイト列を保存し、IDを返す"""
        out_id = str(uuid.uuid4())
        out_path = self._audio_dir / f"{out_id}.wav"
        out_path.write_bytes(wav_bytes)
        self._store[out_id] = out_path
        return out_id

    def get_wav_path(self, audio_id: str) -> Path:
        """IDからWAVファイルパスを取得"""
        path = self._store.get(audio_id)
        if not path or not path.exists():
            raise AudioNotFoundError(f"Audio not found: {audio_id}")
        return path

    def cleanup_old(self, max_files: int = 100) -> int:
        """古いファイルをクリーンアップ（最大保持数を超えたら削除）"""
        if len(self._store) <= max_files:
            return 0

        # 古い順にソート
        sorted_items = sorted(
            self._store.items(),
            key=lambda item: item[1].stat().st_mtime,
        )
        remove_count = len(sorted_items) - max_files
        removed = 0

        for audio_id, path in sorted_items[:remove_count]:
            try:
                path.unlink(missing_ok=True)
                del self._store[audio_id]
                removed += 1
            except OSError:
                pass

        return removed
