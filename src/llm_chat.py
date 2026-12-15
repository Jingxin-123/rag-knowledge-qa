"""问答生成与幻觉防护。

职责：组装 Prompt、调用大模型生成答案，实现溯源与拒答。
- Prompt 模板：角色设定 + 知识库上下文片段 + 严格约束「仅依据上下文回答，禁止编造」
- 拒答逻辑：Top3 最高重排分低于阈值，或检索结果为空 → 回复「当前知识库无相关信息」
- 溯源输出：答案附带引用块原文片段与来源文档名
- 调用 DeepSeek/Qwen API（OpenAI 兼容协议），支持流式输出
"""
from collections import OrderedDict
from typing import Any, Generator

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

try:  # 包方式导入
    from .config import (
        CACHE_ENABLED,
        CACHE_MAX_ITEMS,
        LLM_API_KEY,
        LLM_BASE_URL,
        LLM_MODEL,
        REJECT_THRESHOLD,
    )
except ImportError:  # 脚本方式运行（python src/llm_chat.py）
    from config import (
        CACHE_ENABLED,
        CACHE_MAX_ITEMS,
        LLM_API_KEY,
        LLM_BASE_URL,
        LLM_MODEL,
        REJECT_THRESHOLD,
    )

SYSTEM_PROMPT = (
    "你是一个严谨的中文知识库问答助手。请严格依据提供的知识库上下文回答用户问题。\n"
    "硬性要求：\n"
    "1. 仅依据上下文中的信息回答，禁止编造、禁止使用上下文之外的知识；\n"
    "2. 如果上下文中没有足够信息回答问题，必须明确回答\"当前知识库无相关信息\"，不要猜测；\n"
    "3. 回答使用简体中文，简洁、准确、有条理。"
)

REJECT_MESSAGE = "当前知识库无相关信息"


class LLMChat:
    def __init__(
        self,
        api_key: str | None = LLM_API_KEY,
        base_url: str = LLM_BASE_URL,
        model: str = LLM_MODEL,
        reject_threshold: float = REJECT_THRESHOLD,
        cache_enabled: bool = CACHE_ENABLED,
        cache_max_items: int = CACHE_MAX_ITEMS,
    ):
        if not api_key:
            raise ValueError(
                "未检测到 LLM API Key：请在项目根目录把 .env.example 复制为 .env，"
                "并填写 DEEPSEEK_API_KEY（或 DASHSCOPE_API_KEY）。"
            )
        self.llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=0.1,
            max_retries=2,
        )
        self.reject_threshold = reject_threshold
        self.cache_enabled = cache_enabled
        self.cache_max_items = cache_max_items
        self.cache: OrderedDict[str, tuple[str, bool, list[dict[str, Any]]]] = OrderedDict()

    def _cache_key(self, question: str, contexts: list[dict[str, Any]]) -> str:
        """缓存键：问题 + 上下文指纹（document_id/chunk_index），知识库更新后自动失效。"""
        fingerprint = "|".join(
            f"{c.get('document_id', '')}:{c.get('chunk_index', '')}" for c in contexts
        )
        return f"{question.strip()}||{fingerprint}"

    def _cache_set(self, key: str, value: tuple[str, bool, list[dict[str, Any]]]) -> None:
        if not self.cache_enabled:
            return
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        while len(self.cache) > self.cache_max_items:
            self.cache.popitem(last=False)

    def build_messages(self, question: str, contexts: list[dict[str, Any]]) -> list:
        """组装 Prompt：角色 + 带来源标记的上下文 + 用户问题。"""
        context_text = "\n\n".join(
            f"[{i + 1}]（来源：{c.get('filename', '未知')}，页码 {c.get('page', '-')}）\n{c['text']}"
            for i, c in enumerate(contexts)
        )
        user_content = f"知识库上下文：\n{context_text}\n\n用户问题：{question}"
        return [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_content),
        ]

    def answer(
        self, question: str, contexts: list[dict[str, Any]], stream: bool = True
    ) -> tuple[Generator[str, None, None] | str, bool, list[dict[str, Any]]]:
        """生成答案。

        返回 (答案, 是否拒答, 溯源列表)。
        stream=True 时答案为生成器，逐 token 产出答案文本。
        """
        # 溯源信息：无论是否拒答都返回命中的引用块
        sources = [
            {
                "filename": c.get("filename", ""),
                "document_id": c.get("document_id", ""),
                "page": c.get("page"),
                "chunk_index": c.get("chunk_index"),
                "text": c["text"],
                "rerank_score": c.get("rerank_score", 0.0),
            }
            for c in contexts
        ]

        # 查询缓存：命中直接返回（流式用一次性生成器，首字≈立即）
        cache_key = self._cache_key(question, contexts) if self.cache_enabled else None
        if cache_key is not None and cache_key in self.cache:
            cached_ans, cached_rej, cached_srcs = self.cache[cache_key]
            self.cache.move_to_end(cache_key)
            if stream:
                return self._static_gen(cached_ans), cached_rej, cached_srcs
            return cached_ans, cached_rej, cached_srcs

        # 拒答判定：检索为空，或最高重排分低于阈值
        top_score = contexts[0].get("rerank_score", 0.0) if contexts else 0.0
        if not contexts or top_score < self.reject_threshold:
            if cache_key is not None:
                self._cache_set(cache_key, (REJECT_MESSAGE, True, sources))
            if stream:
                return self._static_gen(REJECT_MESSAGE), True, sources
            return REJECT_MESSAGE, True, sources

        messages = self.build_messages(question, contexts)

        if stream:
            def gen() -> Generator[str, None, None]:
                buf: list[str] = []
                for chunk in self.llm.stream(messages):
                    delta = chunk.content or ""
                    if delta:
                        buf.append(delta)
                        yield delta
                if cache_key is not None:
                    self._cache_set(cache_key, ("".join(buf), False, sources))
            return gen(), False, sources

        resp = self.llm.invoke(messages)
        if cache_key is not None:
            self._cache_set(cache_key, (resp.content, False, sources))
        return resp.content, False, sources

    @staticmethod
    def _static_gen(text: str) -> Generator[str, None, None]:
        def gen() -> Generator[str, None, None]:
            yield text
        return gen()


# 便于命令行调试：python src/llm_chat.py
if __name__ == "__main__":
    from embedding import EmbeddingIndex
    from retriever import HybridRetriever
    from reranker import Reranker

    index = EmbeddingIndex()
    index.load()
    retriever = HybridRetriever(index)
    reranker = Reranker()
    llm = LLMChat()
    q = input("输入问题：")
    cands = retriever.retrieve(q)
    contexts = reranker.rerank(q, cands)
    gen, rejected, sources = llm.answer(q, contexts, stream=True)
    print("\n--- 答案 ---")
    for delta in gen:
        print(delta, end="", flush=True)
    print(f"\n\n（拒答={rejected}，引用 {len(sources)} 条）")
