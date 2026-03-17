"""
FastAPI ルーター — エンドポイント定義

責務:
- HTTPリクエストの受付とレスポンス返却
- WebSocketストリーミング（LLMトークン逐次配信 + 句点区切りTTS先読み）
- 音声コマンド検出 → RuntimeConfig設定追加
- セットアップウィザード用エンドポイント
- サービス層への処理委譲
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from app.command.detector import apply_command, detect_command
from app.config import AppConfig, RuntimeConfig
from app.models import PipelineTimings, TalkTextRequest
from app.services.audio import AudioConversionError, AudioNotFoundError, AudioService
from app.services.llm import OllamaLLM
from app.services.personality import PersonalityService
from app.services.stt import WhisperSTT
from app.services.tts import VoicevoxTTS
from app.services.history import HistoryService
from app.services.summarizer import Summarizer

router = APIRouter()


# =============================================================================
# サービスインスタンス格納（create_app で注入）
# =============================================================================
class _Services:
    config: AppConfig
    runtime: RuntimeConfig
    stt: WhisperSTT
    llm: OllamaLLM
    tts: VoicevoxTTS
    audio: AudioService
    history: HistoryService
    summarizer: Summarizer
    personality: PersonalityService


svc = _Services()


# =============================================================================
# 静的ファイル
# =============================================================================
@router.get("/", response_class=HTMLResponse)
def index():
    html_path = Path(__file__).parent.parent / "static" / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h2>static/index.html が見つかりません</h2>", status_code=500)
    return html_path.read_text(encoding="utf-8")


# =============================================================================
# ヘルスチェック
# =============================================================================
@router.get("/health")
def health():
    return {
        "ok": True,
        "ollama": svc.llm.is_healthy(),
        "voicevox": svc.tts.is_healthy(),
        "model": svc.config.ollama.model,
        "whisper": svc.config.whisper.model,
    }


# =============================================================================
# 設定管理
# =============================================================================
class SettingsUpdate(BaseModel):
    user_name: Optional[str] = None
    persona: Optional[str] = None
    style: Optional[str] = None
    speaker: Optional[int] = None
    ai_name: Optional[str] = None
    ai_emoji: Optional[str] = None


@router.get("/settings")
def get_settings():
    return {
        "user_name": svc.runtime.user_name,
        "speaker": svc.runtime.speaker,
        "style_instructions": svc.runtime.style_instructions,
        "length_instruction": svc.runtime.length_instruction,
        "persona": svc.runtime.persona,
        "ai_name": svc.runtime.ai_name,
        "ai_emoji": svc.runtime.ai_emoji,
        "setup_complete": svc.runtime.setup_complete,
        "personality_prompt": svc.runtime.personality_prompt,
    }


@router.post("/save_settings")
async def save_settings(settings: SettingsUpdate):
    if settings.user_name is not None:
        svc.runtime.user_name = settings.user_name
    if settings.persona is not None:
        svc.runtime.persona = settings.persona
    if settings.style is not None:
        svc.runtime.style_instructions = [settings.style]
    if settings.speaker is not None:
        svc.runtime.speaker = settings.speaker
    if settings.ai_name is not None:
        svc.runtime.ai_name = settings.ai_name
    if settings.ai_emoji is not None:
        svc.runtime.ai_emoji = settings.ai_emoji
    svc.runtime.save_to_file(svc.config.audio_dir / "settings.json")
    return {"status": "ok"}


# =============================================================================
# セットアップウィザード
# =============================================================================
@router.get("/api/setup/status")
def setup_status():
    """セットアップ完了状態を返す"""
    return {
        "setup_complete": svc.runtime.setup_complete,
        "user_name": svc.runtime.user_name,
        "ai_name": svc.runtime.ai_name,
        "ai_emoji": svc.runtime.ai_emoji,
    }


class TTSRequest(BaseModel):
    text: str
    speaker: Optional[int] = None


@router.post("/api/tts")
async def tts_only(req: TTSRequest):
    """テキスト→音声URL（セットアップ中の質問読み上げなどに使用）"""
    speaker = req.speaker if req.speaker is not None else svc.runtime.speaker
    tts_result = await asyncio.to_thread(svc.tts.synthesize, req.text, speaker)
    out_id = svc.audio.save_wav(tts_result.wav_bytes)
    return {"audio_url": f"/audio/{out_id}.wav"}


@router.post("/api/stt")
async def stt_only(audio: UploadFile = File(...)):
    """音声→テキスト変換のみ（セットアップ中の音声入力に使用）"""
    with tempfile.TemporaryDirectory() as td:
        src_path = os.path.join(td, audio.filename or "upload.bin")
        with open(src_path, "wb") as f:
            f.write(await audio.read())
        wav_in = os.path.join(td, "in.wav")
        try:
            svc.audio.convert_to_wav(src_path, wav_in)
        except AudioConversionError as e:
            raise HTTPException(status_code=400, detail=str(e))
        stt_result = await asyncio.to_thread(svc.stt.transcribe, wav_in)
    return {"transcript": stt_result.text or ""}


class ResearchRequest(BaseModel):
    description: str


@router.post("/api/setup/research")
async def research_personality(req: ResearchRequest):
    """キャラクターをWebリサーチして口調サマリ・キーワード・ファクトチェックを返す"""
    result = await asyncio.to_thread(svc.personality.research_character, req.description)
    # character_knowledge を一時保持（setup/complete で使用）
    svc.runtime._pending_character_knowledge = result.character_knowledge
    return {
        "research": result.summary,
        "keywords": result.keywords,
        "image_url": result.image_url,
        "character_knowledge": result.character_knowledge,
        "fact_check": {
            "ok": result.fact_check_ok,
            "verdict": result.fact_check_verdict,
            "confidence": result.fact_check_confidence,
            "notes": result.fact_check_notes,
            "issues": result.issues,
            "corrections": result.corrections,
        },
    }


class SetupCompleteRequest(BaseModel):
    user_name: str
    description: str
    ai_name: Optional[str] = None
    research: Optional[str] = None  # /api/setup/research の結果


@router.post("/api/setup/complete")
async def setup_complete(req: SetupCompleteRequest):
    """
    初期セットアップを完了する。
    LLMで人格を生成し、挨拶音声URLと設定情報を返す。
    """
    # research/complete で一時保持した character_knowledge を取得
    pending_knowledge = getattr(svc.runtime, "_pending_character_knowledge", "")

    # 人格生成（リサーチ結果があれば渡す）
    result = await asyncio.to_thread(
        svc.personality.generate,
        req.description,
        req.user_name,
        req.ai_name or "",
        req.research or "",
        pending_knowledge,
    )

    # RuntimeConfig を更新
    svc.runtime.user_name = req.user_name
    svc.runtime.ai_name = result.ai_name
    svc.runtime.ai_emoji = result.ai_emoji
    svc.runtime.persona = result.persona
    svc.runtime.style_instructions = result.style_instructions
    svc.runtime.personality_prompt = req.description
    svc.runtime.character_knowledge = result.character_knowledge
    svc.runtime.setup_complete = True
    svc.runtime.save_to_file(svc.config.audio_dir / "settings.json")

    # 挨拶音声を生成
    tts_result = await asyncio.to_thread(svc.tts.synthesize, result.greeting, svc.runtime.speaker)
    out_id = svc.audio.save_wav(tts_result.wav_bytes)

    return {
        "ai_name": result.ai_name,
        "ai_emoji": result.ai_emoji,
        "persona": result.persona,
        "style": result.style_instructions,
        "greeting": result.greeting,
        "greeting_audio_url": f"/audio/{out_id}.wav",
    }


# =============================================================================
# 口調調整（セットアップ後の追加変更）
# =============================================================================
class AdjustRequest(BaseModel):
    instruction: str          # 「さらに関西弁も混ぜて」「もっとクールに」など
    mode: str = "add"         # "add"=既存に追加, "replace"=完全置き換え, "edit"=直接上書き


@router.post("/api/personality/adjust")
async def personality_adjust(req: AdjustRequest):
    """
    既存の人格設定を保ったまま口調を調整する。
    mode="add"  : 既存のstyle_instructionsに新しい指示を追加
    mode="replace": 新しい指示で完全に置き換え（再生成）
    """
    instruction = req.instruction.strip()
    if not instruction:
        raise HTTPException(status_code=400, detail="instruction is required")

    if req.mode == "add":
        # 既存スタイルに追記（重複除去）
        current = list(svc.runtime.style_instructions)
        if instruction not in current:
            current.append(instruction)
        svc.runtime.style_instructions = current
        svc.runtime.save_to_file(svc.config.audio_dir / "settings.json")
        svc.history.clear()  # 新スタイルを即反映するため履歴リセット
        return {
            "mode": "add",
            "style_instructions": svc.runtime.style_instructions,
            "ai_name": svc.runtime.ai_name,
            "ai_emoji": svc.runtime.ai_emoji,
        }
    elif req.mode == "edit":
        # 直接上書き: テキストを行分割してstyle_instructionsに設定（LLM不要）
        lines = [
            line.lstrip("・•- \t").strip()
            for line in instruction.splitlines()
            if line.strip() and line.strip() not in ("・", "•", "-")
        ]
        svc.runtime.style_instructions = lines if lines else [instruction]
        svc.runtime.save_to_file(svc.config.audio_dir / "settings.json")
        svc.history.clear()  # 新スタイルを即反映するため履歴リセット
        return {
            "mode": "edit",
            "style_instructions": svc.runtime.style_instructions,
            "ai_name": svc.runtime.ai_name,
            "ai_emoji": svc.runtime.ai_emoji,
        }
    else:
        # 完全置き換え: LLMで再生成 + 会話履歴をリセット（旧キャラのクセを消す）
        result = await asyncio.to_thread(
            svc.personality.generate,
            instruction,
            svc.runtime.user_name or "あなた",
            svc.runtime.ai_name or "",
        )
        svc.runtime.ai_name = result.ai_name
        svc.runtime.ai_emoji = result.ai_emoji
        svc.runtime.persona = result.persona
        svc.runtime.style_instructions = result.style_instructions
        svc.runtime.personality_prompt = instruction
        svc.runtime.save_to_file(svc.config.audio_dir / "settings.json")
        svc.history.clear()  # 旧キャラの会話履歴を消して新スタイルを即反映
        return {
            "mode": "replace",
            "style_instructions": svc.runtime.style_instructions,
            "ai_name": result.ai_name,
            "ai_emoji": result.ai_emoji,
        }


# =============================================================================
# テキスト会話
# =============================================================================
@router.post("/talk_text")
async def talk_text(req: TalkTextRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    speaker = req.speaker if req.speaker is not None else svc.runtime.speaker

    cmd = detect_command(text)
    if cmd.is_command:
        # personality_regen はLLM生成が必要
        if cmd.command_type == "personality_regen" and cmd.detail:
            result = await asyncio.to_thread(
                svc.personality.generate,
                cmd.detail,
                svc.runtime.user_name or "あなた",
                svc.runtime.ai_name or "",
            )
            svc.runtime.ai_name = result.ai_name
            svc.runtime.ai_emoji = result.ai_emoji
            svc.runtime.persona = result.persona
            svc.runtime.style_instructions = result.style_instructions
            svc.runtime.personality_prompt = cmd.detail
            svc.runtime.save_to_file(svc.config.audio_dir / "settings.json")
            response_text = result.greeting
        else:
            response_text = apply_command(cmd, svc.runtime, svc.config.default_system_prompt)
            svc.runtime.save_to_file(svc.config.audio_dir / "settings.json")
            if cmd.command_type == "fact":
                svc.history.add_fact(cmd.detail)
            if cmd.command_type == "reset":
                svc.history.clear()
                svc.history.clear_facts()

        return {
            "text": text,
            "reply": response_text,
            "is_command": True,
            "command_type": cmd.command_type,
            "speaker": svc.runtime.speaker,
            "ai_name": svc.runtime.ai_name,
            "ai_emoji": svc.runtime.ai_emoji,
            "timings": PipelineTimings().to_dict(),
        }

    messages, system = _build_messages(text)
    llm_result = svc.llm.generate(messages, system=system)
    reply_text = _clean_reply(llm_result.text)
    svc.history.add_message("user", text)
    svc.history.add_message("assistant", reply_text)
    _maybe_summarize()

    if not req.return_audio:
        return {
            "text": text,
            "reply": reply_text,
            "speaker": speaker,
            "timings": PipelineTimings(llm_sec=llm_result.elapsed_sec).to_dict(),
        }

    tts_result = svc.tts.synthesize(reply_text, speaker)
    out_id = svc.audio.save_wav(tts_result.wav_bytes)
    return {
        "text": text,
        "reply": reply_text,
        "speaker": speaker,
        "audio_url": f"/audio/{out_id}.wav",
        "timings": PipelineTimings(llm_sec=llm_result.elapsed_sec, tts_sec=tts_result.elapsed_sec).to_dict(),
    }


# =============================================================================
# 音声ファイル会話（REST版）
# =============================================================================
@router.post("/talk_audio")
async def talk_audio(audio: UploadFile = File(...)):
    timings = PipelineTimings()

    with tempfile.TemporaryDirectory() as td:
        src_path = os.path.join(td, audio.filename or "upload.bin")
        with open(src_path, "wb") as f:
            f.write(await audio.read())

        wav_in = os.path.join(td, "in.wav")
        t0 = time.time()
        try:
            svc.audio.convert_to_wav(src_path, wav_in)
        except AudioConversionError as e:
            raise HTTPException(status_code=400, detail=str(e))
        timings.ffmpeg_sec = time.time() - t0

        stt_result = svc.stt.transcribe(wav_in)
        timings.stt_sec = stt_result.elapsed_sec

    transcript = stt_result.text or "（無音）"

    cmd = detect_command(transcript)
    if cmd.is_command:
        if cmd.command_type == "personality_regen" and cmd.detail:
            result = await asyncio.to_thread(
                svc.personality.generate,
                cmd.detail,
                svc.runtime.user_name or "あなた",
                svc.runtime.ai_name or "",
            )
            svc.runtime.ai_name = result.ai_name
            svc.runtime.ai_emoji = result.ai_emoji
            svc.runtime.persona = result.persona
            svc.runtime.style_instructions = result.style_instructions
            svc.runtime.personality_prompt = cmd.detail
            svc.runtime.save_to_file(svc.config.audio_dir / "settings.json")
            response_text = result.greeting
        else:
            response_text = apply_command(cmd, svc.runtime, svc.config.default_system_prompt)
            svc.runtime.save_to_file(svc.config.audio_dir / "settings.json")
            if cmd.command_type == "fact":
                svc.history.add_fact(cmd.detail)
            if cmd.command_type == "reset":
                svc.history.clear()
                svc.history.clear_facts()
                svc.runtime.reset(svc.config.default_system_prompt)
                svc.runtime.save_to_file(svc.config.audio_dir / "settings.json")

        speaker = svc.runtime.speaker
        tts_result = await asyncio.to_thread(svc.tts.synthesize, response_text, speaker)
        timings.tts_sec = tts_result.elapsed_sec
        out_id = svc.audio.save_wav(tts_result.wav_bytes)

        return {
            "transcript": transcript,
            "reply": response_text,
            "is_command": True,
            "command_type": cmd.command_type,
            "speaker": speaker,
            "ai_name": svc.runtime.ai_name,
            "ai_emoji": svc.runtime.ai_emoji,
            "audio_url": f"/audio/{out_id}.wav",
            "timings": timings.to_dict(),
        }

    messages, system = _build_messages(transcript)
    llm_result = svc.llm.generate(messages, system=system)
    timings.llm_sec = llm_result.elapsed_sec
    reply_text = _clean_reply(llm_result.text)

    speaker = svc.runtime.speaker
    tts_result = svc.tts.synthesize(reply_text, speaker)
    timings.tts_sec = tts_result.elapsed_sec
    out_id = svc.audio.save_wav(tts_result.wav_bytes)

    svc.history.add_message("user", transcript)
    svc.history.add_message("assistant", reply_text)

    return {
        "transcript": transcript,
        "reply": reply_text,
        "speaker": speaker,
        "audio_url": f"/audio/{out_id}.wav",
        "timings": timings.to_dict(),
    }


# =============================================================================
# WebSocket ストリーミング
# =============================================================================
@router.websocket("/ws/talk")
async def ws_talk(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            audio_data = await ws.receive_bytes()
            await _handle_ws_audio(ws, audio_data)
    except WebSocketDisconnect:
        pass


async def _handle_ws_audio(ws: WebSocket, audio_data: bytes):
    timings = PipelineTimings()

    await ws.send_json({"type": "status", "step": "converting"})

    with tempfile.TemporaryDirectory() as td:
        src_path = os.path.join(td, "upload.webm")
        with open(src_path, "wb") as f:
            f.write(audio_data)

        wav_in = os.path.join(td, "in.wav")
        t0 = time.time()
        try:
            svc.audio.convert_to_wav(src_path, wav_in)
        except AudioConversionError as e:
            await ws.send_json({"type": "error", "message": str(e)})
            return
        timings.ffmpeg_sec = time.time() - t0

        await ws.send_json({"type": "status", "step": "recognizing"})
        stt_result = await asyncio.to_thread(svc.stt.transcribe, wav_in)
        timings.stt_sec = stt_result.elapsed_sec

    transcript = stt_result.text or "（無音）"
    await ws.send_json({"type": "transcript", "text": transcript})

    if transcript == "（無音）":
        await ws.send_json({"type": "done", "timings": timings.to_dict()})
        return

    # コマンド検出
    cmd = detect_command(transcript)
    if cmd.is_command:
        if cmd.command_type == "personality_regen" and cmd.detail:
            await ws.send_json({"type": "status", "step": "generating_personality"})
            result = await asyncio.to_thread(
                svc.personality.generate,
                cmd.detail,
                svc.runtime.user_name or "あなた",
                svc.runtime.ai_name or "",
            )
            svc.runtime.ai_name = result.ai_name
            svc.runtime.ai_emoji = result.ai_emoji
            svc.runtime.persona = result.persona
            svc.runtime.style_instructions = result.style_instructions
            svc.runtime.personality_prompt = cmd.detail
            svc.runtime.save_to_file(svc.config.audio_dir / "settings.json")
            response_text = result.greeting
            await ws.send_json({
                "type": "personality_changed",
                "ai_name": result.ai_name,
                "ai_emoji": result.ai_emoji,
                "persona": result.persona,
                "reply": response_text,
            })
        else:
            response_text = apply_command(cmd, svc.runtime, svc.config.default_system_prompt)
            svc.runtime.save_to_file(svc.config.audio_dir / "settings.json")
            if cmd.command_type == "fact":
                svc.history.add_fact(cmd.detail)
            if cmd.command_type == "reset":
                svc.history.clear()
                svc.history.clear_facts()
            await ws.send_json({
                "type": "command",
                "command_type": cmd.command_type,
                "reply": response_text,
                "ai_name": svc.runtime.ai_name,
                "ai_emoji": svc.runtime.ai_emoji,
            })

        speaker = svc.runtime.speaker
        try:
            tts_result = await asyncio.to_thread(svc.tts.synthesize, response_text, speaker)
            timings.tts_sec = tts_result.elapsed_sec
            await ws.send_bytes(tts_result.wav_bytes)
        except Exception:
            pass  # TTS失敗時はテキストのみで続行
        await ws.send_json({"type": "done", "timings": timings.to_dict()})
        return

    # 通常会話: LLMストリーミング + 句点区切りTTS
    await ws.send_json({"type": "status", "step": "generating"})
    messages, system = _build_messages(transcript)

    llm_t0 = time.time()
    buffer = ""
    full_reply = ""

    try:
        async for token in svc.llm.stream(messages, system=system):
            buffer += token
            full_reply += token
            await ws.send_json({"type": "token", "text": token})

            if _has_sentence_end(buffer):
                sentence, buffer = _split_at_punctuation(buffer)
                if sentence.strip():
                    speaker = svc.runtime.speaker
                    try:
                        tts_result = await asyncio.to_thread(svc.tts.synthesize, sentence.strip(), speaker)
                        timings.tts_sec += tts_result.elapsed_sec
                        await ws.send_bytes(tts_result.wav_bytes)
                    except Exception:
                        pass  # TTS失敗時はテキストのみで続行

        timings.llm_sec = time.time() - llm_t0

        if buffer.strip():
            speaker = svc.runtime.speaker
            try:
                tts_result = await asyncio.to_thread(svc.tts.synthesize, buffer.strip(), speaker)
                timings.tts_sec += tts_result.elapsed_sec
                await ws.send_bytes(tts_result.wav_bytes)
            except Exception:
                pass  # TTS失敗時はテキストのみで続行

        cleaned_reply = _clean_reply(full_reply.strip())
        svc.history.add_message("user", transcript)
        svc.history.add_message("assistant", cleaned_reply)
        _maybe_summarize()

        await ws.send_json({
            "type": "done",
            "reply": cleaned_reply,
            "timings": timings.to_dict(),
        })
    except Exception as e:
        await ws.send_json({"type": "error", "message": f"エラーが発生しました: {e}"})


@router.get("/audio/{name}")
def get_audio(name: str):
    out_id = name.replace(".wav", "")
    try:
        path = svc.audio.get_wav_path(out_id)
    except AudioNotFoundError:
        raise HTTPException(status_code=404, detail="audio not found")
    return FileResponse(path, media_type="audio/wav", filename="reply.wav")


# =============================================================================
# 内部ヘルパー
# =============================================================================
def _build_messages(user_text: str) -> tuple[list[dict], str]:
    """チャット形式のメッセージリストとシステムプロンプトを構築"""
    system = svc.runtime.get_mission_statement(svc.config.default_system_prompt)

    # 長期記憶をシステムプロンプトに追記
    summary = svc.history.get_latest_summary()
    if summary:
        system += f"\n\n【これまでの会話メモ】\n{summary}"

    facts = svc.history.get_all_facts()
    if facts:
        facts_text = "\n".join([f"- {f}" for f in facts])
        system += f"\n\n【覚えていること】\n{facts_text}"

    # 会話履歴（最新6件に絞り ctx を節約）
    history = svc.history.get_history(limit=6)
    messages: list[dict] = []

    # few-shot例を常に先頭に挿入（履歴があっても口調アンカーとして機能させる）
    few_shots = svc.runtime.get_few_shot_examples()
    messages.extend(few_shots)

    for msg in history:
        messages.append({"role": msg.role, "content": msg.content})

    # 現在のユーザー発話
    messages.append({"role": "user", "content": user_text})

    return messages, system


def _maybe_summarize():
    count = svc.history.get_history_count()
    if count >= 10:
        history = svc.history.get_history(limit=50)
        old_summary = svc.history.get_latest_summary()
        new_summary = svc.summarizer.summarize(history, old_summary)
        svc.history.update_summary(new_summary)
        svc.history.delete_old_history(num_to_keep=4)


_SENTENCE_ENDERS = set("。！？!?")

# モデルが出力しがちな不自然な口癖パターン（先頭マッチ）
import re as _re
_NOISE_PREFIXES = _re.compile(
    r"^(はーはー[、,，。\s]*|ははは[、,，。\s]*|へへへ[、,，。\s]*|ふふふ[、,，。\s]*)",
    flags=_re.UNICODE,
)


def _clean_reply(text: str) -> str:
    """モデル出力の不自然なノイズを除去する"""
    return _NOISE_PREFIXES.sub("", text).strip()


def _has_sentence_end(text: str) -> bool:
    return any(c in _SENTENCE_ENDERS for c in text)


def _split_at_punctuation(text: str) -> tuple[str, str]:
    last_idx = -1
    for i, c in enumerate(text):
        if c in _SENTENCE_ENDERS:
            last_idx = i
    if last_idx == -1:
        return text, ""
    return text[: last_idx + 1], text[last_idx + 1:]
