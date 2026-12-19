"""讀取 Markdown 文件與簡易 front matter。

front matter 裡的 department / access 等欄位在 baseline 不會用到，
但先保留下來：第 3 步做「權限控管」時，就是靠這些 metadata 過濾檢索結果。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    doc_id: str  # 檔名（不含副檔名），評估時用來判斷有沒有檢索到正確文件
    text: str
    metadata: dict = field(default_factory=dict)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """解析 `---` 包住的 `key: value` 區塊。刻意不依賴 PyYAML，保持零依賴、好理解。"""
    if not raw.startswith("---"):
        return {}, raw
    parts = raw.split("---", 2)
    if len(parts) < 3:
        return {}, raw
    meta = {}
    for line in parts[1].strip().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, parts[2].strip()


def load_documents(docs_dir: Path) -> list[Document]:
    docs = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        docs.append(Document(doc_id=path.stem, text=body, metadata=meta))
    return docs
