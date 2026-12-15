"""分批增量入库：控制 8G 内存占用。

用法：.venv\\Scripts\\python ingest_batch.py [batch_size]
第一批用 build() 全量重建（清空旧索引），后续批次用 add() 增量追加。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import DATA_DIR, VECTOR_DIR
from src.loader import DocumentLoader
from src.chunker import TextChunker
from src.embedding import EmbeddingIndex

DEFAULT_BATCH = 10


def main() -> None:
    batch_size = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_BATCH
    loader = DocumentLoader(DATA_DIR)
    files = sorted(
        fp for fp in loader.data_dir.iterdir()
        if fp.suffix.lower() in (".pdf", ".txt", ".md") and fp.is_file()
    )
    print(f"[ingest] 共 {len(files)} 份文档，按每批 {batch_size} 份入库 → {VECTOR_DIR}")

    chunker = TextChunker()
    index = EmbeddingIndex()
    total_chunks = 0
    first = True

    for i in range(0, len(files), batch_size):
        batch = files[i:i + batch_size]
        docs: list = []
        for fp in batch:
            docs.extend(loader.load_one(fp))
        chunks = chunker.chunk_documents(docs)
        if not chunks:
            print(f"[ingest] 批次 {i // batch_size + 1} 切块为空，跳过")
            continue
        if first:
            total_chunks = index.build(chunks)
            first = False
        else:
            added = index.add(chunks)
            total_chunks += added
        print(
            f"[ingest] 批次 {i // batch_size + 1}: {len(batch)} 份 → {len(chunks)} 块"
            f"（累计 {total_chunks}）"
        )

    print(f"[ingest] 完成：{len(files)} 份文档 → {total_chunks} 个文本块 → {VECTOR_DIR}")
    print("[ingest] 现在可运行：.venv\\Scripts\\python src\\app.py 启动问答界面")


if __name__ == "__main__":
    main()
