"""
音声コマンド検出モジュール

ユーザー発話を「設定変更（命令）」と「通常会話」に分類し、
命令の場合は RuntimeConfig に設定を追記する。

設計方針:
- ルールベース（正規表現）で高速に検出
- 漢字・ひらがな両対応
- SYSTEM_PROMPT をすべて書き換えるのではなく、設定を「追加」していく
- personality_regen: キャラ丸ごと変更はLLM生成に委ねる（router側で処理）
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from app.config import RuntimeConfig


@dataclass
class CommandResult:
    """コマンド検出の結果"""
    is_command: bool
    command_type: Optional[str] = None  # style, length, persona, tone, reset, speaker, personality_regen, fact
    detail: Optional[str] = None
    response_text: Optional[str] = None  # ユーザーへの確認応答


# =============================================================================
# パターン定義
# =============================================================================
_COMMAND_PATTERNS: list[tuple[re.Pattern, str, Optional[str], Optional[str]]] = [
    # --- スタイル否定（先に判定しないと肯定パターンにマッチしてしまう） ---
    (re.compile(r"(敬語|丁寧語|ですます)(は|を)?(使わない|やめて|なしで|いらない|使うな)"), "style_remove_keigo", "タメ口でカジュアルに話してください", "了解！タメ口でいくね。"),
    (re.compile(r"(タメ口|カジュアル)(は|を)?(やめて|なしで|いらない)"), "style_remove_tameguchi", "敬語で丁寧に話してください", "わかりました、丁寧な言葉で話しますね。"),

    # --- スタイル変更 ---
    (re.compile(r"(敬語|丁寧語|ですます)で(話|喋|言|答|返|しゃべ|はな|い|こた|かえ)"), "style", "敬語で丁寧に話してください", "わかりました、敬語で話しますね。"),
    (re.compile(r"(タメ口|タメ語|カジュアル|フレンドリー)で(話|喋|言|答|返|しゃべ|はな|い|こた|かえ)"), "style", "タメ口でカジュアルに話してください", "了解！タメ口で話すね。"),
    (re.compile(r"(関西弁|大阪弁|京都弁|神戸弁)で(話|喋|言|答|返|しゃべ|はな|い|こた|かえ|くれ)"), "style", "関西弁で話してください", "わかった！これから関西弁でしゃべるな。"),
    (re.compile(r"(.+?弁|方言)で(話|喋|言|答|返|しゃべ|はな|い|こた|かえ|くれ)"), "style", None, None),
    (re.compile(r"(優しい|やさしい)(口調|感じ)に?(して|で話して|で喋って)"), "style", "優しく穏やかな口調で話してください", "わかりました、優しく話すようにするね。"),
    (re.compile(r"(元気|明るい|テンション高)く?(話して|喋って|答えて|返して|にして)"), "tone", "元気で明るいテンションで話してください", "了解、明るい感じで受け答えするね。"),
    (re.compile(r"(クール|冷静)に?(話して|喋って|答えて|返して|にして)"), "tone", "クールで冷静な口調で話してください", "わかった、クールにいくね。"),

    # --- 長さ変更 ---
    (re.compile(r"(短く|短めに|簡潔に|一言で)(答え|話|言|喋|返|して|こた|はな|い|しゃべ|かえ)"), "length", "できるだけ短く簡潔に答えてください", "わかった、短めに返すね。"),
    (re.compile(r"(長く|詳しく|丁寧に説明)(して|答え|話|い|喋|こた|はな)"), "length", "詳しく丁寧に説明してください", "わかりました、詳しく説明しますね。"),
    (re.compile(r"(もっと短く|もう少し短)"), "length", "もっと短く答えてください", "了解、もっと短くするね。"),

    # --- キャラ丸ごと変更（personality_regen）---
    # 「エルモみたいに話して」「ドラえもん風にしゃべって」「猫っぽく話して」など
    (re.compile(r"(.+?)(みたいに|っぽく|風に)(話して|しゃべって|喋って|話してくれ|しゃべってくれ|にして|して)"), "personality_regen", None, None),
    # 「〇〇になって」「〇〇になりきって」「〇〇のキャラで話して」
    (re.compile(r"(.+?)(になって|になりきって|のつもりで|として話して|のキャラで)"), "personality_regen", None, None),

    # --- キャラ名だけ変更 ---
    (re.compile(r"名前を(.+?)(にして|に変えて|にかえて|にしろ|に設定)"), "persona_name", None, None),

    # --- スピーカー変更 ---
    (re.compile(r"(声|ボイス|スピーカー)を?(\d+)に?(して|変えて|かえて)"), "speaker", None, None),

    # --- リセット ---
    (re.compile(r"(設定|せってい).{0,4}(リセット|初期化|戻して|もどして|元に戻)"), "reset", None, "設定をリセットしました。"),
    (re.compile(r"(元に|もとに)(戻して|もどして)"), "reset", None, "設定を元に戻しました。"),

    # --- 記憶 (Sticky Facts) ---
    (re.compile(r"((.+?)(を|ってこと|ということ)?(覚えておいて|おぼえておいて|記憶して))"), "fact", None, None),
]


def detect_command(text: str) -> CommandResult:
    """ユーザー発話テキストからコマンドを検出する。"""
    text_normalized = text.strip()

    for pattern, cmd_type, detail, response in _COMMAND_PATTERNS:
        match = pattern.search(text_normalized)
        if not match:
            continue

        if cmd_type in ("style_remove_keigo", "style_remove_tameguchi"):
            return CommandResult(
                is_command=True,
                command_type="style_replace",
                detail=detail,
                response_text=response,
            )

        if cmd_type == "fact":
            content = match.group(2).strip()
            return CommandResult(
                is_command=True,
                command_type="fact",
                detail=content,
                response_text=f"了解！「{content}」ってこと、しっかり覚えとくわな。",
            )

        if cmd_type == "personality_regen":
            # 「エルモみたいに」→ group(1) = "エルモ"、全体を description として渡す
            description = text_normalized
            char_name = match.group(1).strip()
            return CommandResult(
                is_command=True,
                command_type="personality_regen",
                detail=description,
                response_text=f"了解！{char_name}風のキャラに変わるね！ちょっと待って。",
            )

        if detail is None and cmd_type == "style":
            d = match.group(1).strip()
            return CommandResult(
                is_command=True,
                command_type="style",
                detail=d,
                response_text=f"了解！{d}で話すね。",
            )

        if cmd_type == "persona_name":
            name = match.group(1).strip()
            return CommandResult(
                is_command=True,
                command_type="persona",
                detail=name,
                response_text=f"わかった！今から名前は「{name}」だよ。",
            )

        if cmd_type == "speaker":
            speaker_id = match.group(2)
            return CommandResult(
                is_command=True,
                command_type="speaker",
                detail=speaker_id,
                response_text=f"ボイスを{speaker_id}番に変更しました。",
            )

        return CommandResult(
            is_command=True,
            command_type=cmd_type,
            detail=detail,
            response_text=response,
        )

    return CommandResult(is_command=False)


def apply_command(result: CommandResult, runtime: RuntimeConfig, base_prompt: str) -> str:
    """
    コマンドを RuntimeConfig に反映し、確認応答テキストを返す。
    personality_regen は router 側で PersonalityService を呼び出すため、ここでは何もしない。
    """
    if not result.is_command or not result.command_type:
        return ""

    match result.command_type:
        case "style_replace":
            # 既存スタイルをすべて新しい指示で上書き（「敬語やめて」などの否定対応）
            runtime.style_instructions = [result.detail] if result.detail else []
        case "style" | "tone":
            if result.detail and result.detail not in runtime.style_instructions:
                runtime.style_instructions.append(result.detail)
        case "length":
            runtime.length_instruction = result.detail
        case "persona":
            runtime.ai_name = result.detail
        case "fact":
            pass  # router 側で history.add_fact() される
        case "speaker":
            try:
                if result.detail:
                    runtime.speaker = int(result.detail)
            except (ValueError, TypeError):
                return "スピーカー番号が正しくないよ。"
        case "reset":
            runtime.reset(base_prompt)
        case "personality_regen":
            pass  # router 側で PersonalityService を呼び出す
        case _:
            pass

    return result.response_text or "設定を更新しました。"
