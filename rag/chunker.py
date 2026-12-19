"""切塊策略。

1. fixed（第 1 步 baseline）：固定字數 + 重疊（sliding window）
2. markdown（第 2.1 步）：依文件結構切塊

為什麼要切塊？
- Embedding 模型把一段文字壓成「一個」向量；整份文件壓成一個向量，各主題會被平均掉。
- 送進 LLM 的 context 有限，切小塊才能只放最相關的片段。

fixed 的已知缺點（baseline 錯誤分析 q42 實際發生）：
- 不看標題、段落、表格結構，表格會被從中間切斷，表頭和數據分到不同塊。
- 塊失去上下文：一塊只寫「每晚 NT$3,800」，卻不知道是哪份文件、哪個版本的規定。

markdown 的做法：
- 依標題切成章節，chunk 不跨章節。
- 以「區塊」（段落、清單、表格）為最小單位打包，不從句子中間切。
- 表格太大時按「列」拆分，每一塊都重複表頭。
- 每一塊開頭加上「《文件標題》 章節 > 小節」，讓 chunk 自帶上下文（contextual header）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .loader import Document

CHUNKERS = ("fixed", "markdown")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------- fixed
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


# ---------------------------------------------------------------- markdown
HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Block:
    kind: str  # paragraph | table
    lines: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def parse_sections(text: str) -> list[tuple[list[str], list[Block]]]:
    """把 Markdown 拆成 [(標題路徑, 區塊列表)]。

    標題路徑例如 ["國內外出差旅費報支辦法（2025 版）", "一、住宿費上限（每晚）"]。
    區塊以空行分隔；連續以 | 開頭的行視為同一個表格。
    """
    sections: list[tuple[list[str], list[Block]]] = []
    path: list[tuple[int, str]] = []
    blocks: list[Block] = []
    current: Block | None = None

    def flush_block():
        nonlocal current
        if current and any(line.strip() for line in current.lines):
            blocks.append(current)
        current = None

    def flush_section():
        nonlocal blocks
        flush_block()
        if blocks:
            sections.append(([t for _, t in path], blocks))
        blocks = []

    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            flush_section()
            level = len(m.group(1))
            path = [(lv, t) for lv, t in path if lv < level] + [(level, m.group(2).strip())]
            continue
        if not line.strip():
            flush_block()
            continue
        kind = "table" if line.lstrip().startswith("|") else "paragraph"
        if current is None or current.kind != kind:
            flush_block()
            current = Block(kind, [])
        current.lines.append(line)
    flush_section()
    return sections


def _split_table(block: Block, size: int) -> list[str]:
    """表格超過 size 時按列拆分，每一塊都帶表頭（前兩行：欄位名稱 + 分隔線）。"""
    header, rows = block.lines[:2], block.lines[2:]
    pieces, current = [], []
    for row in rows:
        if current and len("\n".join(header + current + [row])) > size:
            pieces.append("\n".join(header + current))
            current = []
        current.append(row)
    if current or not pieces:
        pieces.append("\n".join(header + current))
    return pieces


def _split_paragraph(block: Block, size: int) -> list[str]:
    """段落太長時，先依句號、換行切句，再打包；單句仍超長才硬切。"""
    sentences = [s for s in re.split(r"(?<=[。！？\n])", block.text) if s.strip()]
    pieces, current = [], ""
    for s in sentences:
        while len(s) > size:  # 單句就超長，只好硬切
            if current:
                pieces.append(current)
                current = ""
            pieces.append(s[:size])
            s = s[size:]
        if current and len(current) + len(s) > size:
            pieces.append(current)
            current = ""
        current += s
    if current.strip():
        pieces.append(current)
    return [p.strip() for p in pieces]


def _units(block: Block, size: int) -> list[str]:
    if len(block.text) <= size:
        return [block.text]
    return _split_table(block, size) if block.kind == "table" else _split_paragraph(block, size)


def markdown_chunks(doc: Document, size: int) -> list[Chunk]:
    title = doc.metadata.get("title", doc.doc_id)
    chunks: list[Chunk] = []
    for path, blocks in parse_sections(doc.text):
        # H1 通常就是文件標題，不必重複
        crumbs = [p for p in path if p != title]
        header = f"《{title}》" + (" " + " > ".join(crumbs) if crumbs else "")

        units = [u for b in blocks for u in _units(b, size)]
        current: list[str] = []
        for u in units:
            if current and len("\n\n".join(current + [u])) > size:
                chunks.append(_make(doc, len(chunks), header, current))
                current = []
            current.append(u)
        if current:
            chunks.append(_make(doc, len(chunks), header, current))
    return chunks


def _make(doc: Document, i: int, header: str, parts: list[str]) -> Chunk:
    return Chunk(f"{doc.doc_id}#{i}", doc.doc_id, header + "\n" + "\n\n".join(parts), dict(doc.metadata))


# ---------------------------------------------------------------- entry
def chunk_documents(docs: list[Document], size: int, overlap: int, strategy: str = "fixed") -> list[Chunk]:
    if strategy == "fixed":
        return [c for d in docs for c in fixed_size_chunks(d, size, overlap)]
    if strategy == "markdown":
        return [c for d in docs for c in markdown_chunks(d, size)]
    raise ValueError(f"未知的切塊策略 {strategy!r}，可用：{', '.join(CHUNKERS)}")
