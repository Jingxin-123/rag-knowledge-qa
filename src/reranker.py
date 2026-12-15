"""重排模块。

对粗召回 Top10 用 bge-reranker-base（CrossEncoder）以 (query, chunk) 配对二次打分，
精筛 Top3 送入大模型；低于过滤阈值的块直接丢弃。
价值：压缩上下文、减少无关噪声，直接降低幻觉率。
"""
from typing import Any

from sentence_transformers import CrossEncoder

try:  # 包方式导入
    from .config import MODEL_IS_LOCAL, RERANK_FILTER_THRESHOLD, RERANK_MODEL, RERANK_TOP_K
except ImportError:  # 脚本方式运行（python src/reranker.py）
    from config import MODEL_IS_LOCAL, RERANK_FILTER_THRESHOLD, RERANK_MODEL, RERANK_TOP_K


class Reranker:
    def __init__(
        self,
        model_name: str = RERANK_MODEL,
        top_k: int = RERANK_TOP_K,
        filter_threshold: float = RERANK_FILTER_THRESHOLD,
    ):
        self.model_name = model_name
        self.top_k = top_k
        self.filter_threshold = filter_threshold
        self._model: CrossEncoder | None = None

    def _ensure_model(self) -> CrossEncoder:
        if self._model is None:
            # 模型已缓存到本机时强制离线加载（避免联网被墙导致重试超时）；
            # 未缓存时放开下载，保证首次运行能正常拉取模型。
            offline_kwargs = (
                {"automodel_args": {"local_files_only": True},
                 "tokenizer_args": {"local_files_only": True}}
                if MODEL_IS_LOCAL
                else {}
            )
            self._model = CrossEncoder(
                self.model_name,
                max_length=512,
                device="cpu",
                **offline_kwargs,
            )
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int | None = None,
        filter_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """对候选块二次打分，返回按 rerank_score 降序的 TopK。

        rerank_score 为 bge-reranker 输出的相关性概率（0~1）。
        """
        if not candidates:
            return []
        top_k = top_k or self.top_k
        threshold = self.filter_threshold if filter_threshold is None else filter_threshold

        model = self._ensure_model()
        pairs = [(query, c["text"][:1000]) for c in candidates]
        scores = model.predict(pairs, show_progress_bar=False)

        scored: list[dict[str, Any]] = []
        for c, s in zip(candidates, scores):
            item = dict(c)
            item["rerank_score"] = round(float(s), 4)
            scored.append(item)

        # 过滤明显无关块
        if threshold and threshold > 0:
            scored = [x for x in scored if x["rerank_score"] >= threshold]

        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k]


# 便于命令行调试：python src/reranker.py
if __name__ == "__main__":
    from embedding import EmbeddingIndex
    from retriever import HybridRetriever

    index = EmbeddingIndex()
    index.load()
    retriever = HybridRetriever(index)
    reranker = Reranker()
    q = input("输入测试问题：")
    cands = retriever.retrieve(q, top_k=10)
    top = reranker.rerank(q, cands, top_k=3)
    print(f"粗召回 {len(cands)} → 精筛 {len(top)}")
    for r in top:
        print(f"[{r['rerank_score']:.3f}] {r.get('filename')} :: {r['text'][:80]}")
