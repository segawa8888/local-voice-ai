"""
LLM サービス — Ollama APIラッパー

責務:
- Ollama /api/chat への同期・非同期アクセス（チャット形式）
- ストリーミング生成（WebSocket向け）
- タイミング計測
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import AsyncIterator, Protocol, Optional, Union

import requests

from app.config import OllamaConfig


class LLMService(Protocol):
    """LLMサービスのインターフェース"""
    def generate(self, prompt: Union[str, list], system: Optional[str] = None) -> "LLMResult": ...


@dataclass
class LLMResult:
    text: str
    elapsed_sec: float


class OllamaLLM:
    """Ollama /api/chat を使ったチャット形式LLMサービス"""

    def __init__(self, config: OllamaConfig) -> None:
        self._config = config
        self._session = requests.Session()
        self._chat_url = f"{config.host}/api/chat"
        self._gen_url = f"{config.host}/api/generate"

    def _to_messages(self, prompt: Union[str, list]) -> list[dict]:
        """文字列またはメッセージリストを統一形式に変換"""
        if isinstance(prompt, str):
            return [{"role": "user", "content": prompt}]
        return prompt

    def _build_chat_payload(
        self,
        messages: list[dict],
        system: Optional[str] = None,
        *,
        stream: bool = False,
    ) -> dict:
        chat_messages = []
        if system:
            chat_messages.append({"role": "system", "content": system})
        chat_messages.extend(messages)

        return {
            "model": self._config.model,
            "messages": chat_messages,
            "stream": stream,
            "keep_alive": "10m",
            "options": {
                "num_predict": self._config.num_predict,
                "temperature": self._config.temperature,
                "num_ctx": self._config.num_ctx,
            },
        }

    def generate(self, prompt: Union[str, list], system: Optional[str] = None) -> LLMResult:
        """同期一括生成（チャット形式）"""
        messages = self._to_messages(prompt)
        payload = self._build_chat_payload(messages, system=system, stream=False)
        t0 = time.time()

        try:
            r = self._session.post(self._chat_url, json=payload, timeout=180)
            r.raise_for_status()
            data = r.json()
        except requests.RequestException:
            return LLMResult(text="ごめん、うまく返せなかった。", elapsed_sec=time.time() - t0)

        text = (data.get("message", {}).get("content") or "").strip()
        if not text:
            text = "ごめん、うまく返せなかった。"

        return LLMResult(text=text, elapsed_sec=time.time() - t0)

    async def stream(self, prompt: Union[str, list], system: Optional[str] = None) -> AsyncIterator[str]:
        """非同期ストリーミング生成（チャット形式）"""
        import httpx

        messages = self._to_messages(prompt)
        payload = self._build_chat_payload(messages, system=system, stream=True)

        async with httpx.AsyncClient(timeout=180) as client:
            async with client.stream("POST", self._chat_url, json=payload) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    content = data.get("message", {}).get("content")
                    if content:
                        yield content
                    if data.get("done"):
                        break

    def is_healthy(self) -> bool:
        """Ollamaサービスの疎通確認"""
        try:
            r = self._session.get(f"{self._config.host}/api/tags", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            return False
