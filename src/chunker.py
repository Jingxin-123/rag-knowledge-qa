"""文本分块。

固定块大小 + 重叠策略（默认 chunk_size=500、overlap=50），
优先在段落 / 句子边界断开，超长段落强制切分。
每块保留元数据：document_id、filename、chunk_index、page。
对比实验预留：可改 CHUNK_SIZE 对比不同块大小对召回率的影响。
"""
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:  # 包方式导入
    from .config import CHUNK_OVERLAP, CHUNK_SIZE
except ImportError:  # 脚本方式运行（python src/chunker.py）
    from config import CHUNK_OVERLAP, CHUNK_SIZE


class TextChunker:
    """基于 LangChain RecursiveCharacterTextSplitter 的中文分块器。"""

    # 分隔符优先级：段落 > 换行 > 中文句子结束符 > 逗号 > 空格 > 字符
    SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]

    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap 必须小于 chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=self.SEPARATORS,
            length_function=len,
            is_separator_regex=False,
        )

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """把（已清洗的）文档切块，返回带元数据的块列表。

        注意：chunk_overlap 的字符可能落在句中被截断，属预期行为
        （检索时以块为单位，重叠只是兜底保证上下文连续）。
        """
        chunks = self._splitter.split_documents(documents)
        result: list[Document] = []
        seen = set()
        for i, c in enumerate(chunks):
            text = re.sub(r"\s+", " ", c.page_content).strip()
            if not text:
                continue
            # 同一文档内按文本去重（切分器可能产生重复片段）
            key = (c.metadata.get("document_id", ""), text[:80])
            if key in seen:
                continue
            seen.add(key)
            c.page_content = text
            c.metadata["chunk_index"] = i
            result.append(c)
        return result


# 便于命令行调试：python src/chunker.py
if __name__ == "__main__":
    from loader import DocumentLoader

    docs = DocumentLoader().load_all()
    chunks = TextChunker().chunk_documents(docs)
    print(f"共切出 {len(chunks)} 个文本块（chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}）")
    for c in chunks[:3]:
        print(f"--- {c.metadata} ---")
        print(c.page_content[:120])
