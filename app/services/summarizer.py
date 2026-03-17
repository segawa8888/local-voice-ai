"""
会話履歴の要約サービス
"""

from typing import List, Optional
from app.services.history import Message
from app.services.llm import LLMService


class Summarizer:
    def __init__(self, llm: LLMService):
        self.llm = llm

    def summarize(self, messages: List[Message], old_summary: Optional[str] = None) -> str:
        """
        与えられたメッセージ履歴と古い要約から、新しい要約を生成する。
        """
        history_text = "\n".join([f"{m.role}: {m.content}" for m in messages])
        
        prompt = (
            "以下の会話履歴から、今後の対話に必要な「客観的事実」のみを抽出して、箇条書きで整理してください。\n"
            "過去の要約がある場合は、それと新しい履歴を統合して最新の状態に更新してください。\n\n"
            "【過去の要約】\n"
            f"{old_summary or '(なし)'}\n\n"
            "【新しい会話履歴】\n"
            f"{history_text}\n\n"
            "【指示】\n"
            "- ユーザーの名前、年齢、職業、好み、過去の出来事、現在の状況などを抽出すること。\n"
            "- 箇条書き（- 項目）形式で出力し、文章でまとめないこと。\n"
            "- ハルシネーション（履歴にない架空の情報）は絶対に含めないこと。\n"
            "- AIの応答スタイル（方言など）は記録せず、情報の内容のみを抽出すること。\n"
            "- 最大10項目程度に絞ること。\n\n"
            "事実抽出:"
        )

        # 要約時はシステムプロンプトをシンプルにする
        system = "あなたはプロの記録係です。客観的事実のみを抽出して要約してください。"
        
        result = self.llm.generate(prompt, system=system)
        return result.text
