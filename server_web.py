"""
Local Voice AI — エントリーポイント

このファイルは薄いエントリーポイントとして機能し、
サービスの初期化とルーターの登録のみを行う。
ビジネスロジックは app/ 配下のモジュールに委譲。
"""

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import load_config, RuntimeConfig
from app.router import router, svc
from app.services.audio import AudioService
from app.services.history import HistoryService
from app.services.llm import OllamaLLM
from app.services.personality import PersonalityService
from app.services.stt import WhisperSTT
from app.services.tts import VoicevoxTTS
from app.services.summarizer import Summarizer


def create_app() -> FastAPI:
    """アプリケーションファクトリ"""
    config = load_config()

    # --- サービス初期化 ---
    print(f"[init] Whisper model: {config.whisper.model} "
          f"({config.whisper.device}/{config.whisper.compute_type})")
    stt = WhisperSTT(config.whisper)
    print("[init] Whisper loaded")

    llm = OllamaLLM(config.ollama)
    tts = VoicevoxTTS(config.voicevox)
    audio = AudioService(config.audio_dir)
    history = HistoryService(config.audio_dir / "history.sqlite")
    summarizer = Summarizer(llm)
    personality = PersonalityService(llm, brave_api_key=config.brave_api_key)

    # --- 永続化された設定のロード ---
    settings_path = config.audio_dir / "settings.json"
    runtime = RuntimeConfig.load_from_file(settings_path)
    if not runtime:
        print("[init] No existing settings found, using defaults.")
        runtime = RuntimeConfig(
            system_prompt=config.default_system_prompt,
            speaker=config.voicevox.speaker,
        )
    else:
        print(f"[init] Loaded settings from {settings_path}")

    # --- ルーターにサービスを注入 ---
    svc.config = config
    svc.runtime = runtime
    svc.stt = stt
    svc.llm = llm
    svc.tts = tts
    svc.audio = audio
    svc.history = history
    svc.summarizer = summarizer
    svc.personality = personality

    # --- FastAPIアプリ構築 ---
    application = FastAPI(title="Local Voice AI")
    application.include_router(router)

    return application


app = create_app()

if __name__ == "__main__":
    uvicorn.run("server_web:app", host="0.0.0.0", port=8000, reload=True)
