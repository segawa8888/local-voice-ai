"""
会話履歴管理モジュール（SQLite版）
"""

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class Message:
    role: str  # "user" or "assistant"
    content: str
    timestamp: float


class HistoryService:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            # 会話履歴テーブル
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
                """
            )
            # 重要事実テーブル (Sticky Facts)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
                """
            )

            # 会話要約テーブル
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
                """
            )

    def add_message(self, role: str, content: str):
        """メッセージを履歴に追加"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO history (role, content, timestamp) VALUES (?, ?, ?)",
                (role, content, time.time()),
            )

    def get_history(self, limit: int = 10) -> list[Message]:
        """直近の履歴を取得（古い順）"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT role, content, timestamp FROM history ORDER BY id DESC LIMIT ?",
                (limit,),
            )
            rows = cursor.fetchall()
            # 古い順に並べ替え
            return [Message(r, c, t) for r, c, t in reversed(rows)]

    def get_history_count(self) -> int:
        """全履歴件数を取得"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM history")
            return cursor.fetchone()[0]

    def delete_old_history(self, num_to_keep: int):
        """古い履歴を削除し、最新のN件のみ残す"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "DELETE FROM history WHERE id NOT IN (SELECT id FROM history ORDER BY id DESC LIMIT ?)",
                (num_to_keep,),
            )

    def clear(self):
        """履歴を削除"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM history")
            conn.execute("DELETE FROM summaries")

    # --- Conversation Summaries ---
    def get_latest_summary(self) -> Optional[str]:
        """最新の要約を取得"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT content FROM summaries ORDER BY id DESC LIMIT 1")
            row = cursor.fetchone()
            return row[0] if row else None

    def update_summary(self, content: str):
        """要約を更新（追記ではなく最新を1点保持でも良いが、履歴として残す）"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO summaries (content, timestamp) VALUES (?, ?)",
                (content, time.time()),
            )

    # --- Sticky Facts ---
    def add_fact(self, content: str):
        """重要事実を保存"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO facts (content, timestamp) VALUES (?, ?)",
                (content, time.time()),
            )

    def get_all_facts(self) -> list[str]:
        """保存されているすべての重要事実を取得"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT content FROM facts ORDER BY id ASC")
            return [row[0] for row in cursor.fetchall()]

    def clear_facts(self):
        """重要事実をすべて削除"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM facts")
