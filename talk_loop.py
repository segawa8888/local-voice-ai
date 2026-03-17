# talk_loop.py
import os
import time
import json
import uuid
import subprocess
from pathlib import Path

import requests
import speech_recognition as sr
from faster_whisper import WhisperModel

# ========= 設定 =========
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")  # ollama list の表示名に合わせる

VOICEVOX_HOST = os.getenv("VOICEVOX_HOST", "http://127.0.0.1:50021")
VOICEVOX_SPEAKER = int(os.getenv("VOICEVOX_SPEAKER", "1"))  # 好みで変更

WHISPER_SIZE = os.getenv("WHISPER_SIZE", "small")  # 既に動作確認済みの値でOK
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE", "int8")

NUM_PREDICT = int(os.getenv("NUM_PREDICT", "48"))   # まずは短く
NUM_CTX = int(os.getenv("NUM_CTX", "1024"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))

# ここを上げると「無音でも待つ」時間が伸びる
LISTEN_TIMEOUT = 5        # 音声が始まるまで待つ秒数
PHRASE_TIME_LIMIT = 6     # 1発話の最大秒数

TMP_DIR = Path("./tmp_audio")
TMP_DIR.mkdir(exist_ok=True)

SYSTEM_PROMPT = "あなたは短く自然な日本語で返答する対話AIです。返答は1〜2文で簡潔に。"

# ========= Whisper を 1回だけロード =========
print(f"[init] loading whisper model: {WHISPER_SIZE} ({WHISPER_DEVICE}/{WHISPER_COMPUTE})")
whisper_model = WhisperModel(WHISPER_SIZE, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)
print("[init] whisper loaded")

session = requests.Session()

def record_once_to_wav(recognizer: sr.Recognizer, mic: sr.Microphone) -> Path | None:
    """マイクから1発話を録音してwav保存。無音ならNone。"""
    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.4)
        try:
            audio = recognizer.listen(source, timeout=LISTEN_TIMEOUT, phrase_time_limit=PHRASE_TIME_LIMIT)
        except sr.WaitTimeoutError:
            return None

    wav_path = TMP_DIR / f"mic_{uuid.uuid4().hex}.wav"
    wav_path.write_bytes(audio.get_wav_data())
    return wav_path

def transcribe_whisper(wav_path: Path) -> str:
    segments, _info = whisper_model.transcribe(
        str(wav_path),
        language="ja",
        vad_filter=True,
    )
    text = "".join(seg.text for seg in segments).strip()
    return text

def ollama_generate(user_text: str) -> str:
    """Ollama /api/generate をストリーミングで受け、テキストを組み立てる。"""
    prompt = f"{SYSTEM_PROMPT}\n\nユーザー: {user_text}\nアシスタント:"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True,
        "keep_alive": "5m",
        "options": {
            "num_predict": NUM_PREDICT,
            "num_ctx": NUM_CTX,
            "temperature": TEMPERATURE,
        },
    }

    url = f"{OLLAMA_HOST}/api/generate"
    # (接続タイムアウト, 読み取りタイムアウト)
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

def voicevox_tts(text: str) -> Path:
    """VOICEVOXでwav生成して返す。"""
    q = session.post(
        f"{VOICEVOX_HOST}/audio_query",
        params={"text": text, "speaker": VOICEVOX_SPEAKER},
        timeout=(3, 10),
    )
    q.raise_for_status()

    s = session.post(
        f"{VOICEVOX_HOST}/synthesis",
        params={"speaker": VOICEVOX_SPEAKER},
        data=q.text,
        headers={"Content-Type": "application/json"},
        timeout=(3, 30),
    )
    s.raise_for_status()

    out_path = TMP_DIR / f"reply_{uuid.uuid4().hex}.wav"
    out_path.write_bytes(s.content)
    return out_path

def play_wav_mac(wav_path: Path) -> None:
    subprocess.run(["afplay", str(wav_path)], check=False)

def main():
    recognizer = sr.Recognizer()
    mic = sr.Microphone()

    print(f"[init] ollama model: {OLLAMA_MODEL}")
    print("[loop] Ctrl+C で終了")

    while True:
        try:
            wav_path = record_once_to_wav(recognizer, mic)
            if wav_path is None:
                # 無音で待機継続
                continue

            user_text = transcribe_whisper(wav_path)
            if not user_text:
                continue

            print(f"\nUSER: {user_text}")

            t0 = time.time()
            try:
                reply_text = ollama_generate(user_text)
            except requests.exceptions.ReadTimeout:
                reply_text = "ごめん、処理が重い。もう一回言って。"
            except Exception as e:
                reply_text = f"エラーが出た。{type(e).__name__}"

            dt = time.time() - t0
            if not reply_text:
                reply_text = "うまく返せなかった。もう一回言って。"

            print(f"BOT : {reply_text}  ({dt:.1f}s)")

            try:
                reply_wav = voicevox_tts(reply_text)
                play_wav_mac(reply_wav)
            except Exception as e:
                print(f"[voicevox error] {e}")

        except KeyboardInterrupt:
            print("\n[exit]")
            break

if __name__ == "__main__":
    main()

