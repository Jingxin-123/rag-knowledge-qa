"""向量化与向量库构建。

加载 bge-base-zh-v1.5（sentence-transformers / LangChain HuggingFaceEmbeddings），
将文本块编码为 768 维向量，写入 LangChain FAISS 向量库（Cosine 距离）并持久化到 vector_db/。
支持首次构建与增量追加两条路径。
"""
import json
import os
from typing import Any

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document

try:  # 包方式导入
    from .config import DATA_DIR, EMBEDDING_MODEL, QUERY_INSTRUCTION, VECTOR_DIR
    from .loader import DocumentLoader
    from .chunker import TextChunker
except ImportError:  # 脚本方式运行（python src/embedding.py）
    from config import DATA_DIR, EMBEDDING_MODEL, QUERY_INSTRUCTION, VECTOR_DIR
    from loader import DocumentLoader
    from chunker import TextChunker

CHUNKS_META_FILE = "chunks.json"


class EmbeddingIndex:
    """FAISS 向量库封装：构建 / 增量 / 持久化 / 检索。"""

    def __init__(self, vector_dir: str = VECTOR_DIR, model_name: str = EMBEDDING_MODEL):
        self.vector_dir = vector_dir
        self.model_name = model_name
        os.makedirs(vector_dir, exist_ok=True)
        # bge 官方建议：query 加检索指令前缀（passage 不加），在 search() 中手动拼接
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.store: FAISS | None = None
        self.chunks: list[dict[str, Any]] = []  # [{text, document_id, filename, chunk_index, page, vector_id}]

    # ---------- 构建 / 追加 ----------

    def build(self, documents: list[Document]) -> int:
        """首次构建：清空旧索引，写入全部文档切块。返回入库块数。"""
        for i, doc in enumerate(documents):
            doc.metadata["vector_id"] = i  # 与 FAISS 内部索引位置一致
        self.store = FAISS.from_documents(
            documents, self.embeddings, distance_strategy=DistanceStrategy.COSINE
        )
        self._sync_chunks()
        self.save()
        return len(self.chunks)

    def add(self, documents: list[Document]) -> int:
        """增量追加：在现有索引上追加新文档切块。返回新增块数。"""
        if self.store is None:
            if os.path.exists(os.path.join(self.vector_dir, "index.pkl")):
                self.load()
            else:
                self.store = FAISS.from_documents(
                    [], self.embeddings, distance_strategy=DistanceStrategy.COSINE
                )
        base = len(self.chunks) if self.chunks else 0
        for i, doc in enumerate(documents):
            doc.metadata["vector_id"] = base + i  # 追加在现有块之后
        self.store.add_documents(documents)
        self._sync_chunks()
        self.save()
        return len(self.chunks) - base

    # ---------- 持久化 ----------

    def save(self) -> None:
        if self.store is not None:
            self.store.save_local(self.vector_dir)
        with open(os.path.join(self.vector_dir, CHUNKS_META_FILE), "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

    def load(self) -> None:
        if not os.path.exists(os.path.join(self.vector_dir, "index.pkl")):
            raise FileNotFoundError(
                f"向量库不存在（{self.vector_dir}）。请先运行：py -3.10 src\\embedding.py 构建索引"
            )
        self.store = FAISS.load_local(
            self.vector_dir, self.embeddings, allow_dangerous_deserialization=True
        )
        meta_path = os.path.join(self.vector_dir, CHUNKS_META_FILE)
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
        else:
            self._sync_chunks()

    # ---------- 检索 ----------

    def search(self, query: str, k: int = 10) -> list[dict[str, Any]]:
        """向量语义检索，返回 [{'vector_id','score','text','document_id','filename','chunk_index','page'}]。

        score 为余弦相似度（0~1，越大越相关）。
        """
        if self.store is None:
            self.load()
        # bge 官方建议：检索时给 query 加指令前缀（passage 不加）
        query_for_embed = (QUERY_INSTRUCTION + query) if QUERY_INSTRUCTION else query
        # similarity_search_with_score 在 COSINE 策略下返回余弦距离（0~2，越小越近）
        docs_with_dist = self.store.similarity_search_with_score(query_for_embed, k=k)
        results = []
        for doc, dist in docs_with_dist:
            results.append(self._to_record(doc, score=round(1.0 - dist, 4)))
        return results

    # ---------- 内部 ----------

    def _sync_chunks(self) -> None:
        """从向量库 docstore 同步全部块（text + metadata），供 BM25 与 UI 使用。"""
        if self.store is None:
            return
        records = []
        for i in range(self.store.index.ntotal):
            doc_id = self.store.index_to_docstore_id.get(i)
            if doc_id is None:
                continue
            doc = self.store.docstore.search(doc_id)
            if doc is not None:
                records.append(self._to_record(doc, score=None))
        self.chunks = records

    @staticmethod
    def _to_record(doc: Document, score: float | None) -> dict[str, Any]:
        meta = doc.metadata
        return {
            "vector_id": meta.get("vector_id", None),
            "text": doc.page_content,
            "document_id": meta.get("document_id", ""),
            "filename": meta.get("filename", ""),
            "chunk_index": meta.get("chunk_index", None),
            "page": meta.get("page", None),
            "score": score,
        }

    def clear(self) -> None:
        """清空向量库（仅删索引文件，data/ 原始文档不受影响）。"""
        for name in os.listdir(self.vector_dir):
            fp = os.path.join(self.vector_dir, name)
            if os.path.isfile(fp):
                os.remove(fp)
        self.store = None
        self.chunks = []


def build_index() -> None:
    """命令行入口：加载 data/ 全部文档 → 切块 → 构建向量库。"""
    loader = DocumentLoader(DATA_DIR)
    docs = loader.load_all()
    if not docs:
        print("没有可入库的文档，请先把 PDF/TXT 放入 data/ 目录。")
        return
    chunker = TextChunker()
    chunks = chunker.chunk_documents(docs)
    if not chunks:
        print("切块结果为空，请检查文档内容。")
        return
    index = EmbeddingIndex()
    n = index.build(chunks)
    print(f"[embedding] 入库完成：{len(docs)} 页文档 → {n} 个文本块 → {VECTOR_DIR}")
    print("[embedding] 现在可以运行：py -3.10 src\\app.py 启动问答界面")


if __name__ == "__main__":
    build_index()
