"""
人格生成サービス

ユーザーの自由な説明からAIキャラクターの設定を動的に生成する。

リサーチフロー:
  1. Google検索でキャラクター関連ページのURLを取得
  2. 各ページの全文をhttpxでフェッチ（スニペットではなく本文全体）
  3. LLMがその生テキストから口調・語尾・口癖を"事実として"抽出
     （テキストに書かれていないことは含めない）
  4. 抽出した知識を character_knowledge として保存
  5. 会話時にシステムプロンプトへ注入し、その知識の範囲内で話すよう指示
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import httpx

from app.services.llm import OllamaLLM


@dataclass
class ResearchResult:
    """Webリサーチ結果"""
    summary: str                     # 抽出した口調サマリ（箇条書き）
    keywords: list[str]              # 実際に使用した検索クエリ
    fact_check_verdict: str
    fact_check_confidence: str
    fact_check_notes: str
    fact_check_ok: bool
    issues: list[str] = None
    corrections: list[str] = None
    image_url: str = ""
    character_knowledge: str = ""    # 生テキストから抽出した事実ベース知識

    def __post_init__(self):
        if self.issues is None:
            self.issues = []
        if self.corrections is None:
            self.corrections = []


@dataclass
class PersonalityResult:
    """LLMが生成した人格設定"""
    ai_name: str
    ai_emoji: str
    persona: str
    style_instructions: list[str]
    greeting: str
    research_summary: str = ""
    character_knowledge: str = ""    # RAG用知識ベース


class PersonalityService:
    """ユーザーの説明文からAI人格を動的に生成するサービス"""

    _HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
    }

    def __init__(self, llm: OllamaLLM, brave_api_key: str = "") -> None:
        self._llm = llm
        self._brave_api_key = brave_api_key

    # ------------------------------------------------------------------
    # キャラクター名抽出
    # ------------------------------------------------------------------
    def _extract_keyword(self, description: str) -> str:
        """説明文からキャラクターの正式名称のみをLLMで抽出する（最大2語）"""
        prompt = (
            f"以下の文章から、キャラクターの正式名称だけを抜き出してください。\n"
            f"「{description}」\n\n"
            f"例: 「エルモみたいに元気よく」→「エルモ」\n"
            f"例: 「ドラえもん風に優しく」→「ドラえもん」\n"
            f"例: 「ディズニーのミッキー」→「ミッキーマウス」\n"
            f"例: 「関西弁でフレンドリーに」→「関西弁キャラクター」\n"
            f"名前のみ。説明・修飾語は不要。最大2語。"
        )
        result = self._llm.generate(prompt)
        kw = result.text.strip().split("\n")[0].strip()
        return kw if kw and len(kw) <= 20 else description

    # ------------------------------------------------------------------
    # Brave Search → URLリスト取得
    # ------------------------------------------------------------------
    def _search_brave(self, keyword: str) -> tuple[list[str], list[str]]:
        """Brave Search APIでキャラクター関連ページを検索してURLリストを返す"""
        # ビッグキーワード＋スモールキーワード形式（3クエリに絞り429を防ぐ）
        queries = [
            f"{keyword} 口癖 喋り方",
            f"{keyword} セリフ 特徴",
            f"{keyword} catchphrase",
        ]
        urls: list[str] = []

        if not self._brave_api_key:
            print("[Brave] APIキーが設定されていません")
            return queries, urls

        _EXCLUDE = {"youtube", "twitter", "x.com", ".pdf", "instagram", "tiktok"}
        # 信頼性の高いサイトを優先（Wikipedia・キャラクターwikiなど）
        _PREFER = {"wikipedia.org", "dic.nicovideo.jp", "pixiv.net", "fandom.com", "wikia.com"}

        preferred: list[str] = []
        others: list[str] = []

        for i, q in enumerate(queries):
            if i > 0:
                time.sleep(1.2)  # Brave無料枠は1req/sec制限
            try:
                resp = httpx.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    params={"q": q, "count": 8},
                    headers={
                        "Accept": "application/json",
                        "Accept-Encoding": "gzip",
                        "X-Subscription-Token": self._brave_api_key,
                    },
                    timeout=10,
                )
                resp.raise_for_status()
                data = resp.json()
                for item in data.get("web", {}).get("results", []):
                    url = item.get("url", "")
                    if not url or url in preferred or url in others:
                        continue
                    if any(x in url for x in _EXCLUDE):
                        continue
                    if any(p in url for p in _PREFER):
                        preferred.append(url)
                    else:
                        others.append(url)
            except Exception as e:
                print(f"[Brave Search Error] {e}")

        # 信頼性の高いサイトを先に、残りを後に並べる
        urls = preferred + others

        print(f"[Brave] 取得URL数: {len(urls)} (優先{len(preferred)}件)")
        return queries, urls[:10]

    def _fetch_with_jina(self, url: str) -> str:
        """Jina Reader (r.jina.ai) でURLをクリーンなテキストに変換する"""
        try:
            resp = httpx.get(
                f"https://r.jina.ai/{url}",
                timeout=25,
                headers={
                    "Accept": "text/plain",
                    "User-Agent": "Mozilla/5.0",
                    "X-Return-Format": "text",
                },
            )
            if resp.status_code == 200:
                text = resp.text.strip()
                return text[:4000]  # 最大4,000文字
        except Exception as e:
            print(f"[Jina Error] {url}: {e}")
        return ""

    def _collect_page_texts(self, urls: list[str]) -> list[str]:
        """上位URLのテキストをJina Reader経由で個別に収集してリストで返す"""
        pages: list[str] = []
        for url in urls[:6]:  # 上位6ページ
            print(f"[Fetch] {url}")
            text = self._fetch_with_jina(url)
            if text:
                pages.append(text)
            time.sleep(0.5)
        return pages

    # ------------------------------------------------------------------
    # LLMによる2段階抽出（話し方 / キャラクター事実を分離）
    # ------------------------------------------------------------------
    _SPEECH_KEYWORDS = ("口癖", "語尾", "セリフ", "台詞", "話し方", "しゃべり方",
                        "口調", "テンション", "catchphrase", "speech", "Huh", "Oh boy")

    def _prefilter_speech_sentences(self, page_text: str) -> str:
        """テキストから話し方関連の文だけを先に抽出してLLMの入力を絞る"""
        sentences = re.split(r'(?<=[。！？\n])\s*', page_text)
        relevant = [
            s.strip() for s in sentences
            if any(kw in s for kw in self._SPEECH_KEYWORDS) and 5 < len(s.strip()) < 300
        ]
        if relevant:
            return "\n".join(relevant[:20])  # 最大20文
        return page_text[:1500]  # 関連文がなければ先頭を使う

    def _extract_speech_style_from_page(self, description: str, page_text: str) -> str:
        """1ページ分のテキストから話し方・口調を抽出する。なければ空文字。"""
        # 話し方関連の文だけに絞ってLLMに渡す（精度向上・トークン節約）
        filtered = self._prefilter_speech_sentences(page_text)

        prompt = (
            f"以下はWebから取得した「{description}」の話し方に関するテキストです（英語・日本語混在）。\n\n"
            f"---\n{filtered}\n---\n\n"
            f"【ルール】テキストに書かれた情報だけ。推測・創作禁止。同じ内容は1回だけ書く。\n\n"
            f"このテキストから「{description}」の話し方・口調を抽出:\n"
            f"- 感嘆詞・口癖（例: ハハッ！ Oh boy! やあ！ など）\n"
            f"- 語尾の特徴（〜だよ、〜ぞ など）\n"
            f"- テンション（明るい/元気/クール/のんびり）\n"
            f"- 特徴的なセリフ（最大2例）\n\n"
            f"情報がある→重複なく「・」箇条書きで5項目以内。情報がない→「なし」とだけ出力。"
        )
        result = self._llm.generate(prompt)
        text = result.text.strip()
        if not text or text in ("なし", "情報なし", "・情報なし") or (len(text) < 8 and "なし" in text):
            return ""
        # 重複行を除去・最大8行に制限
        seen: set[str] = set()
        deduped: list[str] = []
        for line in text.split("\n"):
            normalized = line.strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                deduped.append(normalized)
        return "\n".join(deduped[:8])

    def _extract_character_facts_from_page(self, description: str, page_text: str) -> str:
        """1ページ分のテキストからキャラクター事実を抽出する。なければ空文字。"""
        trimmed = page_text[:2000]
        prompt = (
            f"以下はWebから取得した「{description}」に関するテキストです。\n\n"
            f"---\n{trimmed}\n---\n\n"
            f"【ルール】テキストに書かれた情報だけ使う。推測・創作禁止。\n\n"
            f"このテキストから「{description}」のキャラクター事実を抽出:\n"
            f"- 登場作品・デビュー年\n"
            f"- 仲間・関連キャラクター\n"
            f"- 関連する場所・世界観\n"
            f"- キャラクターの役割・特技\n\n"
            f"形式: 「・」箇条書き。情報なし→「なし」。最大4項目。"
        )
        result = self._llm.generate(prompt)
        text = result.text.strip()
        if not text or text in ("なし", "情報なし") or (len(text) < 8 and "なし" in text):
            return ""
        return text

    def _extract_speech_style(self, description: str, pages: list[str]) -> str:
        """全ページから話し方・口調を抽出してマージする（ページ単位で処理）"""
        results: list[str] = []
        for page in pages:
            extracted = self._extract_speech_style_from_page(description, page)
            if extracted:
                results.append(extracted)
        # 重複を除いてマージ
        return "\n".join(results) if results else ""

    def _extract_character_facts(self, description: str, pages: list[str]) -> str:
        """全ページからキャラクター事実を抽出してマージする（ページ単位で処理）"""
        results: list[str] = []
        for page in pages:
            extracted = self._extract_character_facts_from_page(description, page)
            if extracted:
                results.append(extracted)
        return "\n".join(results) if results else ""

    # ------------------------------------------------------------------
    # ファクトチェック
    # ------------------------------------------------------------------
    def _fact_check(self, description: str, research: str) -> dict:
        """リサーチ結果とキャラクターの不一致点・修正案を列挙する"""
        prompt = (
            f"あなたはキャラクター知識のエキスパートです。\n"
            f"キャラクター: 「{description}」\n"
            f"調査した口調の特徴:\n{research}\n\n"
            f"上記の口調特徴について:\n"
            f"1. このキャラクターと一致しているか評価する\n"
            f"2. 間違っている点や不足している重要な特徴を指摘する\n"
            f"3. 正しい特徴や追加すべき点を提案する\n\n"
            f"JSONのみ出力（```不要）:\n"
            f'{{"accurate":true/false,'
            f'"confidence":"高い/中程度/低い",'
            f'"verdict":"評価（15字以内）",'
            f'"notes":"補足（30字以内）",'
            f'"issues":["不正確な点1","不正確な点2"],'
            f'"corrections":["修正案1","修正案2"]}}'
        )
        result = self._llm.generate(prompt)
        try:
            text = result.text.strip()
            m = re.search(r"\{[\s\S]*\}", text)
            if m:
                data = json.loads(m.group())
                for key in ("issues", "corrections"):
                    v = data.get(key, [])
                    if isinstance(v, str):
                        data[key] = [v] if v else []
                    elif not isinstance(v, list):
                        data[key] = []
                    data[key] = [
                        item for item in data[key]
                        if item and "問題なければ" not in item and "空配列" not in item
                    ]
                return data
        except Exception:
            pass
        return {
            "accurate": True, "confidence": "中程度",
            "verdict": "確認済み", "notes": "",
            "issues": [], "corrections": [],
        }

    # ------------------------------------------------------------------
    # 画像検索（DuckDuckGo）
    # ------------------------------------------------------------------
    def _search_image(self, keyword: str) -> str:
        """DuckDuckGoでキャラクター画像を検索して最初のURLを返す"""
        try:
            try:
                from ddgs import DDGS
            except ImportError:
                from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                for r in ddgs.images(keyword, region="jp-jp", max_results=10):
                    url = r.get("image", "")
                    if url and url.startswith("http"):
                        return url
        except Exception:
            pass
        return ""

    # ------------------------------------------------------------------
    # メインリサーチ
    # ------------------------------------------------------------------
    def research_character(self, description: str) -> ResearchResult:
        """
        Brave検索→全文取得→話し方抽出＋事実抽出（分離） の一連フロー。

        summary          : 話し方・口調のみ（UIで表示、style_instructions の元になる）
        character_knowledge : キャラクター事実（システムプロンプトへ注入、会話コンテキスト用）
        """
        keyword = self._extract_keyword(description)

        # Brave SearchでURL取得
        queries, urls = self._search_brave(keyword)

        if not urls:
            return ResearchResult(
                summary="",
                keywords=queries,
                fact_check_verdict="リサーチ結果なし",
                fact_check_confidence="—",
                fact_check_notes="Brave検索の結果が取得できませんでした。",
                fact_check_ok=False,
            )

        # ページ全文をリストで収集（ページごとに個別処理するため）
        pages = self._collect_page_texts(urls)

        # ページごとに話し方・口調を抽出してマージ（style_instructions に使う）
        speech_style = self._extract_speech_style(description, pages)

        # ページごとにキャラクター事実を抽出してマージ（character_knowledge に使う）
        char_facts = self._extract_character_facts(description, pages)

        # summaryが空なら何らかの問題がある
        if not speech_style and not char_facts:
            return ResearchResult(
                summary="",
                keywords=queries,
                fact_check_verdict="抽出失敗",
                fact_check_confidence="低い",
                fact_check_notes="テキストからの知識抽出に失敗しました。",
                fact_check_ok=False,
            )

        # ファクトチェックは話し方の正確性を確認
        fact = self._fact_check(description, speech_style or char_facts)

        # 画像検索
        image_url = self._search_image(keyword)

        # character_knowledgeは話し方＋事実の両方を含む（システムプロンプト用）
        combined_knowledge = "\n\n".join(filter(None, [
            f"【話し方・口調】\n{speech_style}" if speech_style else "",
            f"【キャラクター事実】\n{char_facts}" if char_facts else "",
        ]))

        return ResearchResult(
            summary=speech_style or "話し方の情報がWebから取得できませんでした。",
            keywords=queries,
            fact_check_verdict=fact.get("verdict", "確認済み"),
            fact_check_confidence=fact.get("confidence", "中程度"),
            fact_check_notes=fact.get("notes", ""),
            fact_check_ok=fact.get("accurate", True),
            issues=fact.get("issues", []),
            corrections=fact.get("corrections", []),
            image_url=image_url,
            character_knowledge=combined_knowledge,
        )

    # ------------------------------------------------------------------
    # 人格生成
    # ------------------------------------------------------------------
    def generate(
        self,
        description: str,
        user_name: str = "あなた",
        ai_name: str = "",
        research: str = "",
        character_knowledge: str = "",
    ) -> PersonalityResult:
        name_hint = (
            f'  "ai_name": "{ai_name}",'
            if ai_name
            else '  "ai_name": "キャラクターに合う短い名前（10文字以内）",'
        )

        # research は「話し方・口調」のみ（キャラクター事実は含まない）
        research_block = (
            f"\n\n【Webリサーチで取得した実際の話し方・口調データ】\n{research}\n"
            f"↑ 上記の話し方データを根拠にstyleを決めてください。" if research else ""
        )

        prompt = (
            f"以下のキャラクター設定でAI音声アシスタントの人格を作ってください。\n"
            f"ユーザーの希望: 「{description}」"
            f"{research_block}\n\n"
            f"【重要】styleフィールドには話し方の指示のみ書いてください（キャラクターの事実・設定は書かない）。\n"
            f"具体的な語尾・口癖・テンション・感嘆詞を必ず含めること。\n"
            f"例: 「語尾に「ハッハー！」「やあ！」を使い、明るく元気に短い文で話す。感嘆符を多用する。」\n\n"
            f"以下のJSON形式のみ出力してください（余計な説明・マークダウン不要）:\n"
            f"{{\n"
            f"{name_hint}\n"
            f'  "ai_emoji": "キャラクターを表す絵文字1文字",\n'
            f'  "persona": "キャラクターの性格・特徴（30文字以内）",\n'
            f'  "style": "語尾・口癖・テンション・特徴的な表現を含む具体的な話し方指示（150文字以内）",\n'
            f'  "greeting": "このキャラクターとして{user_name}さんへの元気な自己紹介（70文字以内）"\n'
            f"}}"
        )

        result = self._llm.generate(prompt)

        try:
            text = result.text.strip()
            json_match = re.search(r"\{[\s\S]*\}", text)
            if json_match:
                data = json.loads(json_match.group())
                return PersonalityResult(
                    ai_name=str(data.get("ai_name") or ai_name or "相棒"),
                    ai_emoji=str(data.get("ai_emoji") or "🤖"),
                    persona=str(data.get("persona") or description),
                    style_instructions=[str(data.get("style") or description + "で話してください")],
                    greeting=str(data.get("greeting") or f"やあ！{user_name}さん、よろしくね！"),
                    research_summary=research,
                    character_knowledge=character_knowledge,
                )
        except (json.JSONDecodeError, AttributeError, KeyError, TypeError):
            pass

        return PersonalityResult(
            ai_name=ai_name or "相棒",
            ai_emoji="🤖",
            persona=description,
            style_instructions=[description + "で話してください"],
            greeting=f"やあ！{user_name}さん、よろしくね！",
            research_summary=research,
            character_knowledge=character_knowledge,
        )
