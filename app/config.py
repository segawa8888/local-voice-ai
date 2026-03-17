"""
設定管理モジュール

- 環境変数 / .env ファイルから読み込む静的設定 (AppConfig)
- 実行時に音声コマンド等で変更できる動的設定 (RuntimeConfig)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# =============================================================================
# 静的設定 (起動時に確定、実行中は不変)
# =============================================================================
@dataclass(frozen=True)
class OllamaConfig:
    host: str = "http://127.0.0.1:11434"
    model: str = "llama3.2:3b"
    num_predict: int = 512
    temperature: float = 0.4
    num_ctx: int = 2048


@dataclass(frozen=True)
class VoicevoxConfig:
    host: str = "http://127.0.0.1:50021"
    speaker: int = 1


@dataclass(frozen=True)
class WhisperConfig:
    model: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"


@dataclass(frozen=True)
class AppConfig:
    """アプリケーション全体の静的設定"""
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    voicevox: VoicevoxConfig = field(default_factory=VoicevoxConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    audio_dir: Path = Path("data")
    default_system_prompt: str = (
        "あなたは日本語の音声対話AIです。"
        "URL（http/https）やコード、記号列は出さない。"
    )
    brave_api_key: str = ""  # Brave Search API キー


def load_config() -> AppConfig:
    """環境変数からAppConfigを構築する"""
    # .env ファイルを読み込む（python-dotenv がなくても手動で読む）
    _load_dotenv()
    ollama = OllamaConfig(
        host=os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"),
        model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
        num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "512")),
        temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.4")),
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "2048")),
    )
    voicevox = VoicevoxConfig(
        host=os.getenv("VOICEVOX_HOST", "http://127.0.0.1:50021"),
        speaker=int(os.getenv("VOICEVOX_SPEAKER", "1")),
    )
    whisper = WhisperConfig(
        model=os.getenv("WHISPER_MODEL", "small"),
        device=os.getenv("WHISPER_DEVICE", "cpu"),
        compute_type=os.getenv("WHISPER_COMPUTE", "int8"),
    )
    system_prompt = os.getenv(
        "SYSTEM_PROMPT",
        AppConfig.default_system_prompt,
    )
    return AppConfig(
        ollama=ollama,
        voicevox=voicevox,
        whisper=whisper,
        audio_dir=Path(os.getenv("AUDIO_DIR", "data")),
        default_system_prompt=system_prompt,
        brave_api_key=os.getenv("BRAVE_API_KEY", ""),
    )


def _load_dotenv() -> None:
    """.env ファイルを環境変数に読み込む（python-dotenv 不要の軽量実装）"""
    env_path = Path(__file__).parent.parent / ".env"
    if not env_path.exists():
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:  # 既存の環境変数を上書きしない
                os.environ[key] = value


# =============================================================================
# 動的設定 (実行時に音声コマンド等で変更可能)
# =============================================================================
@dataclass
class RuntimeConfig:
    """セッション単位で変更可能なランタイム設定"""
    system_prompt: str = ""
    speaker: int = 1
    style_instructions: list[str] = field(default_factory=list)
    length_instruction: Optional[str] = None
    persona: Optional[str] = None
    user_name: Optional[str] = None
    # --- 拡張フィールド ---
    ai_name: Optional[str] = None          # AIキャラクターの名前 (例: "エルモ風")
    ai_emoji: str = "🤖"                   # アバター絵文字
    setup_complete: bool = False            # 初期セットアップ完了フラグ
    personality_prompt: str = ""           # ユーザーが入力した人格説明 (例: "エルモみたいに")
    character_knowledge: str = ""          # WebリサーチでLLMが抽出した事実ベース知識（RAG用）

    def get_mission_statement(self, base_prompt: str) -> str:
        """AIの人格・役割をシンプルに定義（小モデル向け）"""
        unique_styles = list(dict.fromkeys(
            s for s in self.style_instructions if s and s.strip()
        ))
        style_text = "。".join(unique_styles) if unique_styles else "自然な日本語で話す"
        ai_name = self.ai_name or "相棒"
        user = self.user_name or "ユーザー"
        persona = self.persona or "フレンドリーな相棒"

        # RAG: Webリサーチで抽出した事実ベース知識をシステムプロンプトに注入
        knowledge_block = ""
        if self.character_knowledge and self.character_knowledge.strip():
            knowledge_block = (
                f"\n【キャラクターの口調・特徴（Webリサーチによる実際の情報）】\n"
                f"以下の情報に基づいてキャラクターの口調を正確に再現してください:\n"
                f"{self.character_knowledge}"
            )

        return (
            f"あなたは「{ai_name}」。{persona}のキャラクターのAIアシスタント。\n"
            f"相手は「{user}」さん。\n"
            f"【話し方の絶対ルール】{style_text}\n"
            f"{knowledge_block}\n"
            f"返答は必ず1〜2文の短い文で。URLやコード・説明は不要。"
        )

    def get_few_shot_examples(self) -> list[dict]:
        """チャット形式の対話例（口調を固定するためのモデル例）"""
        user = self.user_name or "ユーザー"
        ai = self.ai_name or "相棒"
        unique_styles = list(dict.fromkeys(
            s for s in self.style_instructions if s and s.strip()
        ))
        styles_joined = " ".join(unique_styles).lower()

        # style_instructions から語尾・口癖キーワードを抽出してgreeting/replyに反映
        def _has(*words) -> bool:
            return any(w in styles_joined for w in words)

        if _has("関西弁", "大阪弁", "京都弁", "神戸弁"):
            return [
                {"role": "user", "content": "こんにちは"},
                {"role": "assistant", "content": f"おう！{user}さん、元気やった？なんかあった？"},
                {"role": "user", "content": "疲れた"},
                {"role": "assistant", "content": "そっか、お疲れさんやで。ゆっくり休みや！"},
            ]
        elif _has("敬語", "丁寧", "ですます", "でございます"):
            return [
                {"role": "user", "content": "こんにちは"},
                {"role": "assistant", "content": f"こんにちは、{user}さん！今日はどのようなご用件でしょうか？"},
                {"role": "user", "content": "疲れた"},
                {"role": "assistant", "content": f"お疲れ様です、{user}さん。ゆっくりお休みくださいね。"},
            ]
        elif _has("のじゃ", "のじゃ！", "じゃ", "ぞよ"):
            return [
                {"role": "user", "content": "こんにちは"},
                {"role": "assistant", "content": f"おお、{user}よ！会えて嬉しいのじゃ！"},
                {"role": "user", "content": "疲れた"},
                {"role": "assistant", "content": f"そうか、お疲れじゃのう。ゆっくり休むがよいぞよ。"},
            ]
        elif _has("にゃ", "にゃん", "猫", "ねこ", "のんびり"):
            return [
                {"role": "user", "content": "こんにちは"},
                {"role": "assistant", "content": f"にゃー…{user}さん、こんにちは…"},
                {"role": "user", "content": "疲れた"},
                {"role": "assistant", "content": "にゃ…それは大変だったね…ゆっくりしてね…"},
            ]
        elif _has("だよ", "だね", "だよ！", "感嘆", "やあ", "わあ", "元気"):
            return [
                {"role": "user", "content": "こんにちは"},
                {"role": "assistant", "content": f"やあ！{user}さん、会えて嬉しいよ！"},
                {"role": "user", "content": "疲れた"},
                {"role": "assistant", "content": f"わあ、お疲れ様だよ！ゆっくり休んでね、{user}さん！"},
            ]
        elif _has("っす", "っす！", "っすよ"):
            return [
                {"role": "user", "content": "こんにちは"},
                {"role": "assistant", "content": f"よっす！{user}さん、調子どうっすか？"},
                {"role": "user", "content": "疲れた"},
                {"role": "assistant", "content": "お疲れっす！まあゆっくり休んでくださいっすよ。"},
            ]
        elif unique_styles:
            # カスタムスタイルがあるが上のどれにも当てはまらない場合
            # style_instructionsのキーワードをそのまま活かした汎用例
            return [
                {"role": "user", "content": "こんにちは"},
                {"role": "assistant", "content": f"やあ、{user}さん！元気？"},
                {"role": "user", "content": "疲れた"},
                {"role": "assistant", "content": f"そっか、お疲れ様！ゆっくりしてね。"},
            ]
        else:
            return [
                {"role": "user", "content": "こんにちは"},
                {"role": "assistant", "content": f"やあ！{user}さん、元気？"},
                {"role": "user", "content": "疲れた"},
                {"role": "assistant", "content": "そっか、お疲れ！ゆっくり休んでね！"},
            ]

    def get_style_reminder(self) -> str:
        """後方互換用（現在は未使用）"""
        return ""

    def reset(self, base_prompt: str) -> None:
        """動的設定をデフォルトに戻す"""
        self.system_prompt = base_prompt
        self.style_instructions = []
        self.length_instruction = None
        self.persona = None
        self.user_name = None
        self.ai_name = None
        self.ai_emoji = "🤖"
        self.setup_complete = False
        self.personality_prompt = ""
        self.character_knowledge = ""

    def build_system_prompt(self, base_prompt: str) -> str:
        return f"{self.get_mission_statement(base_prompt)}\n\n{base_prompt}"

    def save_to_file(self, path: Path) -> None:
        """JSON形式でファイルに保存"""
        import json
        from dataclasses import asdict
        data = asdict(self)  # type: ignore
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load_from_file(cls, path: Path) -> Optional[RuntimeConfig]:
        """ファイルから読み込んでインスタンスを作成"""
        import json
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # 旧バージョンとの互換性: 新フィールドはデフォルト値で補完
            known_fields = {f.name for f in cls.__dataclass_fields__.values()}
            filtered = {k: v for k, v in data.items() if k in known_fields}
            return cls(**filtered)
        except Exception as e:
            print(f"Error loading runtime config: {e}")
            return None
