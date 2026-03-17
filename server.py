# server.py
import os
import json
import time
from typing import Optional

import requests
from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

# ====== 設定 ======
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
API_KEY = os.getenv("API_KEY", "")

VOICEVOX_HOST = os.getenv("VOICEVOX_HOST", "http://127.0.0.1:50021")
VOICEVOX_SPEAKER = int(os.getenv("VOICEVOX_SPEAKER", "1"))

NUM_PREDICT = int(os.getenv("NUM_PREDICT", "48"))
NUM_CTX = int(os.getenv("NUM_CTX", "1024"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))

SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "あなたは日本語の音声対話AIです。返答は1文、最大40文字。URL（http/https）やコード、記号列は出さない。"
)

session = requests.Session()
app = FastAPI(title="Local Voice AI Server", version="0.1.0")


# ====== 入出力スキーマ ======
class TalkRequest(BaseModel):
    text: str
    speaker: Optional[int] = None  # 指定があれば上書き
    return_audio: bool = True      # falseならテキストだけ返す


def ollama_generate(user_text: str) -> str:
    prompt = f"{SYSTEM_PROMPT}\n\nユーザー: {user_text}\nアシスタント:"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True,
        "keep_alive": "10m",
        "options": {
            "num_predict": NUM_PREDICT,
            "num_ctx": NUM_CTX,
            "temperature": TEMPERATURE,
        },
    }
    url = f"{OLLAMA_HOST}/api/generate"

    try:
        with session.post(url, json=payload, stream=True, timeout=(3, 60)) as r:
            r.raise_for_status()
            chunks = []
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                data = json.loads(line)
                if "response" in data:
                    chunks.append(data["response"])
                if data.get("done"):
                    break
        return "".join(chunks).strip()
    except requests.exceptions.ReadTimeout:
        return "ごめん、処理が重い。もう一度言って。"
    except Exception as e:
        # 実運用ではログに出す。ここでは簡易にメッセージ返却。
        return f"エラーが出た: {type(e).__name__}"


def voicevox_synthesize(text: str, speaker: int) -> bytes:
    # audio_query
    q = session.post(
        f"{VOICEVOX_HOST}/audio_query",
        params={"text": text, "speaker": speaker},
        timeout=(3, 10),
    )
    q.raise_for_status()

    # synthesis
    s = session.post(
        f"{VOICEVOX_HOST}/synthesis",
        params={"speaker": speaker},
        data=q.text,
        headers={"Content-Type": "application/json"},
        timeout=(3, 30),
    )
    s.raise_for_status()
    return s.content


@app.get("/health")
def health():
    # 依存サービス疎通を軽く確認
    try:
        ov = session.get(f"{OLLAMA_HOST}/api/tags", timeout=(2, 5))
        vv = session.get(f"{VOICEVOX_HOST}/version", timeout=(2, 5))
        return {
            "ok": True,
            "ollama": ov.status_code,
            "voicevox": vv.status_code,
            "model": OLLAMA_MODEL,
        }
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={"ok": False, "error": type(e).__name__},
        )


@app.post("/talk")
def talk(req: TalkRequest, x_api_key: str = Header(None)):
    if not API_KEY:
        raise HTTPException(status_code=500, detail="API_KEY is not set on server")
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid api key")

    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    speaker = req.speaker if req.speaker is not None else VOICEVOX_SPEAKER

    t0 = time.time()
    reply_text = ollama_generate(text)
    llm_sec = time.time() - t0

    if not req.return_audio:
        return {
            "text": text,
            "reply": reply_text,
            "speaker": speaker,
            "llm_sec": round(llm_sec, 3),
        }

    try:
        wav_bytes = voicevox_synthesize(reply_text, speaker)
    except requests.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"voicevox http error: {e}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"voicevox error: {type(e).__name__}")

    return Response(content=wav_bytes, media_type="audio/wav")


