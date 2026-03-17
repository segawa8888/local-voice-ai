# Local Voice AI 仕様書

## 概要

ローカル環境で動作する日本語音声対話AIシステム。
ユーザーの発話を認識し、AIが応答テキストを生成、音声合成して返答する。
会話履歴・ユーザー情報を記憶し、音声コマンドでパーソナライズ可能。

---

## システム構成図

```
┌──────────────────────────────────────────────────────┐
│              ブラウザ / CLI クライアント               │
│         (static/index.html  /  talk_loop.py)          │
└────────────────────┬─────────────────────────────────┘
                     │ WebSocket / REST
┌────────────────────▼─────────────────────────────────┐
│              FastAPI サーバー (server_web.py)          │
│                                                        │
│  ┌─────────────────────────────────────────────────┐  │
│  │              Router (app/router.py)              │  │
│  │                                                  │  │
│  │  ┌────────────┐   ┌──────────┐  ┌────────────┐  │  │
│  │  │ AudioSvc   │   │ STT Svc  │  │  LLM Svc   │  │  │
│  │  │ (ffmpeg)   │→  │(Whisper) │→ │  (Ollama)  │  │  │
│  │  └────────────┘   └──────────┘  └─────┬──────┘  │  │
│  │                                        │         │  │
│  │  ┌──────────────────┐  ┌──────────────▼──────┐  │  │
│  │  │  HistoryService  │  │    TTS Svc           │  │  │
│  │  │  (SQLite)        │  │    (VOICEVOX)        │  │  │
│  │  └──────────────────┘  └─────────────────────┘  │  │
│  │                                                  │  │
│  │  ┌──────────────────┐  ┌─────────────────────┐  │  │
│  │  │  CommandDetector │  │  Summarizer          │  │  │
│  │  │  (regex)         │  │  (LLM経由)           │  │  │
│  │  └──────────────────┘  └─────────────────────┘  │  │
│  └─────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────┘
        │                │                │
   Ollama:11434   VOICEVOX:50021     SQLite (local)
   (LLM推論)     (音声合成)         (履歴/設定)
```

---

## 音声会話フロー

```
ユーザー発話
    │
    ▼
[AudioService] webm → WAV変換 (ffmpeg, 24kHz mono)
    │
    ▼
[WhisperSTT] 音声認識 → 日本語テキスト
    │
    ▼
[CommandDetector] 音声コマンド判定
    │
    ├─ コマンドあり → RuntimeConfig更新 → 設定保存 → 応答返却
    │
    └─ 通常会話
          │
          ▼
       [HistoryService] 会話履歴・サマリー・Facts取得
          │
          ▼
       [Router] プロンプト構築
          (ミッション + スタイル + Few-shot + 履歴 + Facts + ユーザー入力)
          │
          ▼
       [OllamaLLM] ストリーミング生成
          │  (トークンをWebSocketで逐次送信)
          ▼
       [VoicevoxTTS] 文末(。！？)ごとに音声合成
          │
          ▼
       クライアントへ音声チャンク送信
          │
          ▼
       [HistoryService] 会話を保存
          │
          ▼
       履歴10件超 → [Summarizer] 自動要約 → 古い履歴を削除
```

---

## モジュール一覧

### サーバー・エントリーポイント

| ファイル | 役割 |
|---|---|
| `server_web.py` | FastAPI アプリ起動・ルーター登録 |
| `server.py` | シンプルなREST APIサーバー（旧版） |
| `talk_loop.py` | CLI版ループ（マイク入力→コンソール出力） |

### 設定 (app/config.py)

- **AppConfig** : 静的設定（モデル名・ホスト・APIパラメータ）
  - OllamaConfig, VoicevoxConfig, WhisperConfig
- **RuntimeConfig** : 動的設定（音声コマンドで変更可）
  - `user_name`, `persona`, `style_instructions`, `speaker`
  - `save_to_file()` / `load_from_file()` で `data/settings.json` に永続化

### APIモデル (app/models.py)

- **TalkTextRequest** : テキスト入力リクエスト
- **PipelineTimings** : 各処理ステップのレイテンシ記録

### サービス層 (app/services/)

| サービス | ファイル | 機能 |
|---|---|---|
| AudioService | `audio.py` | ffmpegで音声フォーマット変換、WAVファイル管理 |
| WhisperSTT | `stt.py` | faster-whisperで音声→日本語テキスト変換 |
| OllamaLLM | `llm.py` | Ollama APIとのHTTP通信（同期・ストリーミング） |
| VoicevoxTTS | `tts.py` | VOICEVOXで日本語テキスト→WAV音声合成 |
| HistoryService | `history.py` | SQLiteで会話履歴・Facts・サマリー管理 |
| Summarizer | `summarizer.py` | LLMを使った会話履歴の自動要約 |

### コマンド検出 (app/command/)

- **CommandDetector** (`detector.py`) : 正規表現ベースの音声コマンド判定
  - 対応コマンド例:
    - スタイル変更 : 「敬語で話して」「関西弁で話して」
    - トーン変更 : 「元気よく」「クールに」
    - 応答長 : 「短く答えて」「詳しく説明して」
    - ペルソナ : 「名前を〇〇にして」
    - 声変更 : 「声を3に変えて」
    - 記憶 : 「〇〇ってこと覚えておいて」
    - リセット : 「設定をリセット」

### ルーター (app/router.py)

#### REST エンドポイント

| メソッド | パス | 説明 |
|---|---|---|
| GET | `/` | index.html 返却 |
| GET | `/health` | 各サービスの死活確認 |
| GET | `/settings` | 現在の RuntimeConfig 取得 |
| POST | `/save_settings` | RuntimeConfig 更新・保存 |
| POST | `/talk_text` | テキスト入力による会話 |
| POST | `/talk_audio` | 音声ファイル入力による会話 |
| GET | `/audio/{name}` | 生成音声ファイルのダウンロード |

#### WebSocket エンドポイント

| パス | 説明 |
|---|---|
| `/ws/talk` | リアルタイム音声会話（バイナリ受信 → トークン/音声チャンク送信） |

---

## データストア

### SQLite (data/history.sqlite)

| テーブル | カラム | 説明 |
|---|---|---|
| `history` | id, role, content, timestamp | ユーザー/AI会話ログ |
| `facts` | id, content, timestamp | 永続記憶（Facts） |
| `summaries` | id, content, timestamp | 要約ログ |

### JSONファイル (data/settings.json)

- RuntimeConfig のシリアライズ（起動時にロード）

---

## 外部依存サービス

| サービス | デフォルトURL | 用途 |
|---|---|---|
| Ollama | localhost:11434 | LLM推論（llama3.2:3b） |
| VOICEVOX | localhost:50021 | 日本語音声合成 |
| Whisper | ローカルロード | 音声認識（small モデル） |

---

## 主要環境変数

```
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2:3b
OLLAMA_NUM_PREDICT=512
OLLAMA_TEMPERATURE=0.4
OLLAMA_NUM_CTX=2048

VOICEVOX_HOST=http://127.0.0.1:50021
VOICEVOX_SPEAKER=1

WHISPER_MODEL=small
WHISPER_DEVICE=cpu
WHISPER_COMPUTE=int8
```

---

## 起動方法

```bash
# Webサーバー（推奨）
python -m uvicorn server_web:app --reload

# CLIループ
python talk_loop.py
```
