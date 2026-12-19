"""Naive 切塊：固定字數 + 重疊（sliding window）。

為什麼要切塊？
- Embedding 模型有輸入長度上限，而且一段向量只能代表「一個主題」；整份文件壓成一個向量，細節會被平均掉。
- 送進 LLM 的 context 有限，切小塊才能只放最相關的片段。

為什麼要重疊？
- 固定長度會把句子、表格從中間切斷。重疊 50 字可以讓跨邊界的資訊至少完整出現在其中一塊。

已知缺點（這正是 baseline 要暴露的問題，第 2 步會用語意切塊改善）：
- 不看標題、段落、表格結構，常常一塊裡有半個條文。
- 塊與塊之間失去「這段屬於哪一章」的上下文。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .loader import Document


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


def fixed_size_chunks(doc: Document, size: int, overlap: int) -> list[Chunk]:
    if size <= 0:
        raise ValueError("chunk size 必須大於 0")
    if not 0 <= overlap < size:
        raise ValueError("overlap 必須介於 0 與 size 之間")

    text = doc.text
    step = size - overlap
    chunks = []
    for i, start in enumerate(range(0, max(len(text) - overlap, 1), step)):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(Chunk(f"{doc.doc_id}#{i}", doc.doc_id, piece, dict(doc.metadata)))
    return chunks


def chunk_documents(docs: list[Document], size: int, overlap: int) -> list[Chunk]:
    return [c for d in docs for c in fixed_size_chunks(d, size, overlap)]
