"""文档加载与清洗。

读取 data/ 目录下的 PDF/TXT 文档，提取纯文本并清洗噪声。
PDF 用 LangChain PyPDFLoader 逐页提取；TXT 直接读文件。
输出：LangChain Document 列表，metadata 含 document_id、filename、page。
"""
import os
import re
from collections import Counter
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

try:  # 包方式导入（from src.loader import ...）
    from .config import DATA_DIR
except ImportError:  # 脚本方式运行（python src/loader.py）
    from config import DATA_DIR

# 水印 / 页眉页脚噪声关键词（命中即删行，可按需增删）
WATERMARK_KEYWORDS = [
    "机密",
    "内部资料",
    "仅供内部",
    "www.",
    "http://",
    "https://",
    "版权所有",
    "copyright",
    "第 页",
    "第页",
]

# 中文标点归一化映射：全角/变体 → 半角标准形式
_PUNCT_MAP = {
    "，": ",", "。": ".", "！": "!", "？": "?", "：": ":", "；": ";",
    "（": "(", "）": ")", "【": "[", "】": "]", "《": "<", "》": ">",
    "“": "\"", "”": "\"", "‘": "'", "’": "'", "、": ",", "·": "-",
    "—": "-", "…": "...", "　": " ", "\u00a0": " ", "\u200b": "",
    "\ufeff": "",
}


def normalize_punct(text: str) -> str:
    """中文标点归一化：全角转半角、统一引号、去除零宽字符。"""
    return "".join(_PUNCT_MAP.get(ch, ch) for ch in text)


def clean_text(text: str, filename: str = "", global_counter: Counter | None = None) -> str:
    """清洗规则：去空行、行首行尾空白、水印行、重复页眉页脚行，标点归一化。

    global_counter: 全文行频次统计（由 load 阶段统一计算），
    用于识别跨页重复的页眉页脚 / 页码行。
    """
    if not text:
        return ""

    lines = [ln.strip() for ln in text.splitlines()]

    # 1) 删除水印 / 噪声关键词行
    lines = [
        ln for ln in lines
        if not any(kw.lower() in ln.lower() for kw in WATERMARK_KEYWORDS)
    ]

    # 2) 删除重复页眉页脚 / 页码：全文出现 >=3 次且长度 <=40 的短行
    if global_counter is not None:
        lines = [
            ln for ln in lines
            if not (len(ln) <= 40 and global_counter.get(ln, 0) >= 3)
        ]

    # 3) 去除空行、压缩行内多余空白
    lines = [re.sub(r"[ \t]+", " ", ln) for ln in lines if ln]
    text = "\n".join(lines)

    # 4) 中文标点归一化
    text = normalize_punct(text)
    return text.strip()


class DocumentLoader:
    """加载 data/ 目录下全部 PDF/TXT 文档，返回清洗后的 Document 列表。"""

    def __init__(self, data_dir: str = DATA_DIR):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def load_all(self) -> list[Document]:
        documents: list[Document] = []
        files = [
            fp for fp in sorted(self.data_dir.iterdir())
            if fp.suffix.lower() in (".pdf", ".txt", ".md") and fp.is_file()
        ]
        if not files:
            print(f"[loader] 警告：{self.data_dir} 下没有 PDF/TXT/MD 文档，请先放入文档。")
            return documents

        # 先统计全文行频次，用于页眉页脚识别
        global_counter: Counter = Counter()
        for fp in files:
            global_counter.update(self._raw_lines(fp))

        for fp in files:
            docs = self.load_one(fp, global_counter)
            documents.extend(docs)
            print(f"[loader] 已加载：{fp.name}（{len(docs)} 页）")
        return documents

    def load_one(self, fp: Path, global_counter: Counter | None = None) -> list[Document]:
        """加载单个文档，按页返回 Document，metadata 含 document_id/filename/page。"""
        doc_id = fp.stem
        filename = fp.name
        pages: list[Document] = []

        if fp.suffix.lower() == ".pdf":
            try:
                loader = PyPDFLoader(str(fp))
                raw_pages = loader.load()  # 每页一个 Document，metadata["page"] 0-based
            except Exception as e:
                print(f"[loader] PDF 解析失败，跳过 {fp.name}: {e}")
                return pages
            for i, page in enumerate(raw_pages, start=1):
                if page.page_content and page.page_content.strip():
                    pages.append(
                        Document(
                            page_content=clean_text(page.page_content, filename, global_counter),
                            metadata={"source": str(fp), "page": i},
                        )
                    )
        else:
            # TXT / Markdown：按 UTF-8 纯文本读入（Markdown 语法原样保留，由分块器处理）
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception as e:
                print(f"[loader] TXT 读取失败，跳过 {fp.name}: {e}")
                return pages
            pages.append(
                Document(
                    page_content=clean_text(text, filename, global_counter),
                    metadata={"source": str(fp), "page": 1},
                )
            )

        for doc in pages:
            doc.metadata["document_id"] = doc_id
            doc.metadata["filename"] = filename
        return pages

    def _raw_lines(self, fp: Path) -> list[str]:
        """提取文档原始行（用于全文行频次统计），不参与清洗。"""
        lines: list[str] = []
        try:
            if fp.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(fp))
                for page in loader.load():
                    lines.extend(page.page_content.splitlines())
            else:
                lines.extend(fp.read_text(encoding="utf-8", errors="ignore").splitlines())
        except Exception:
            pass
        return [ln.strip() for ln in lines if ln.strip()]


# 便于命令行调试：python src/loader.py
if __name__ == "__main__":
    docs = DocumentLoader().load_all()
    print(f"共加载 {len(docs)} 页文本。")
    for d in docs[:3]:
        print(f"--- {d.metadata.get('filename')} p{d.metadata.get('page')} ---")
        print(d.page_content[:200])
