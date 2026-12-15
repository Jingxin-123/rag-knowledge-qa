"""混合检索（核心亮点）。

融合两条检索路：
1. 向量路：query 编码后 FAISS 余弦检索，取 TopN
2. 关键词路：rank_bm25 对全库块打分（中文 bigram 分词，专有名词/术语命中），取 TopN
融合：两路分数各自 min-max 归一化后按权重加权（默认 0.5/0.5，可调），去重后取 TopK。
"""
import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

try:  # 包方式导入
    from .config import BM25_WEIGHT, RETRIEVE_TOP_K, VECTOR_WEIGHT
    from .embedding import EmbeddingIndex
except ImportError:  # 脚本方式运行（python src/retriever.py）
    from config import BM25_WEIGHT, RETRIEVE_TOP_K, VECTOR_WEIGHT
    from embedding import EmbeddingIndex

# 标点集合（过滤纯标点 bigram）
_PUNCT_SET = set(".,;:!?()[]{}<>\"'+-=，。；：！？（）【】《》…·—")


def tokenize_cn(text: str) -> list[str]:
    """中文检索 tokenizer：字符 bigram，无需 jieba，对专有名词命中友好。"""
    text = re.sub(r"\s+", "", text.lower())
    if not text:
        return []
    if len(text) <= 2:
        return [text]
    grams = [text[i:i + 2] for i in range(len(text) - 1)]
    return [g for g in grams if not all(ch in _PUNCT_SET for ch in g)]


class HybridRetriever:
    def __init__(
        self,
        embed_index: EmbeddingIndex,
        vector_weight: float = VECTOR_WEIGHT,
        bm25_weight: float = BM25_WEIGHT,
        top_k: int = RETRIEVE_TOP_K,
    ):
        if vector_weight + bm25_weight <= 0:
            raise ValueError("权重之和必须大于 0")
        self.embed = embed_index
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.top_k = top_k
        self.bm25: BM25Okapi | None = None
        self._corpus_chunks: list[dict[str, Any]] = []

    def build_bm25(self) -> None:
        """基于当前向量库的 chunks 构建 BM25 索引（chunks 变化后需重建）。"""
        self._corpus_chunks = list(self.embed.chunks)
        corpus = [tokenize_cn(c["text"]) for c in self._corpus_chunks]
        self.bm25 = BM25Okapi(corpus)

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """混合检索：返回按融合分降序的 TopK 候选块。"""
        top_k = top_k or self.top_k
        if self.embed.store is None:
            self.embed.load()
        if self.bm25 is None or len(self._corpus_chunks) != len(self.embed.chunks):
            self.build_bm25()

        # ---- 1) 向量路：余弦相似度 Top(2K) ----
        vec_hits = self.embed.search(query, k=top_k * 2)

        # ---- 2) 关键词路：BM25 分数 Top(2K) ----
        bm25_hits: list[dict[str, Any]] = []
        bm25_scores = self.bm25.get_scores(tokenize_cn(query))
        order = np.argsort(bm25_scores)[::-1]
        for i in order[: top_k * 2]:
            if bm25_scores[i] <= 0:
                continue
            c = self._corpus_chunks[int(i)]
            bm25_hits.append({**c, "score": float(bm25_scores[i])})

        # ---- 3) 归一化 + 加权融合 + 去重 ----
        merged: dict[int, dict[str, Any]] = {}
        self._fuse(merged, vec_hits, self.vector_weight)
        self._fuse(merged, bm25_hits, self.bm25_weight)

        results = sorted(merged.values(), key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    @staticmethod
    def _fuse(merged: dict[int, dict[str, Any]], hits: list[dict[str, Any]], weight: float) -> None:
        """min-max 归一化单路分数后，按权重累加进 merged（以 vector_id 去重）。"""
        if not hits or weight <= 0:
            return
        scores = [h["score"] for h in hits]
        mn, mx = min(scores), max(scores)
        span = (mx - mn) or 1.0
        for h in hits:
            vid = h.get("vector_id")
            if vid is None:
                continue
            norm = (h["score"] - mn) / span
            if vid not in merged:
                merged[vid] = dict(h)
                merged[vid]["score"] = norm * weight
            else:
                merged[vid]["score"] += norm * weight


# 便于命令行调试：python src/retriever.py
if __name__ == "__main__":
    index = EmbeddingIndex()
    index.load()
    retriever = HybridRetriever(index)
    q = input("输入测试问题：")
    for r in retriever.retrieve(q, top_k=5):
        print(f"[{r['score']:.3f}] {r.get('filename')} p{r.get('page')} :: {r['text'][:80]}")
