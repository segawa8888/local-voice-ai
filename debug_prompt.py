import sys
import os
from pathlib import Path

# プロジェクトルートを追加
sys.path.append(os.getcwd())

from app.config import load_config, RuntimeConfig
from app.services.history import HistoryService

def test_prompt():
    config = load_config()
    history = HistoryService(config.audio_dir / "history.sqlite")
    
    # settings.json から読み込み
    runtime = RuntimeConfig.load_from_file(config.audio_dir / "settings.json")
    if not runtime:
        print("Settings not found")
        return

    # ダミーのユーザー入力
    user_text = "最近仕事が忙しすぎて、もう限界や。なんか励ましてや。"
    
    # 履歴を取得（最新20件 / 10往復分）
    history_data = history.get_history(limit=20)
    history_lines = []
    for msg in history_data:
        role_label = "ユーザー" if msg.role == "user" else "AI"
        history_lines.append(f"{role_label}: {msg.content}")
    history_text = "\n".join(history_lines)

    facts = history.get_all_facts()
    facts_text = "\n".join([f"- {f}" for f in facts]) if facts else "(なし)"

    mission = runtime.get_mission_statement()
    base_rules = f"【基本ルール】\n{runtime.system_prompt or config.default_system_prompt}"
    style_reminder = runtime.get_style_reminder()

    prompt = (
        f"{mission}\n\n"
        f"{base_rules}\n\n"
        f"【これまでの対話の文脈】\n"
        f"{history_text or '（履歴なし）'}\n\n"
        f"【補足情報（永続的な記憶）】\n"
        f"{facts_text}\n\n"
        f"ユーザー: {user_text}\n\n"
        f"{style_reminder}\n"
        f"AI:"
    )
    
    with open("/tmp/actual_prompt.txt", "w", encoding="utf-8") as f:
        f.write(prompt)
    print("Prompt saved to /tmp/actual_prompt.txt")

if __name__ == "__main__":
    test_prompt()
