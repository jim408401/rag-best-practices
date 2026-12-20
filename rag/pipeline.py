"""Naive RAG 主流程：檢索 → 組 prompt → 生成。

    question ──embed──► query vector ──cosine top-k──► chunks ──prompt──► LLM ──► answer
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .chunker import Chunk, chunk_documents
from .config import Config
from .llm import OllamaClient
from .loader import load_documents
from .vector_store import VectorStore

SYSTEM_PROMPT = """你是「星澄科技」的內部知識助理。請只根據【參考資料】回答使用者的問題。
規則：
1. 答案必須來自參考資料，不可以自行編造或使用外部知識。
2. 如果參考資料中找不到答案，請直接回答「根據現有資料無法回答」。
3. 回答請使用繁體中文，簡潔明確，並在句末用 [來源: 文件ID] 標註出處。"""


VERSION_FILTERS = ("off", "exclude", "annotate")

VERSION_RULE = """
4. 每份參考資料都標有【狀態】與【生效日】。若同一件事有多個版本，一律以「現行」且生效日最新的版本回答；
   「已廢止」的內容只有在使用者明確詢問舊制時才可引用，否則不要列出舊版規定。"""


def is_active(chunk: Chunk) -> bool:
    return chunk.metadata.get("status", "active") != "deprecated"


def _ref_header(c: Chunk, annotate: bool) -> str:
    if not annotate:
        return f"[文件ID: {c.doc_id}]"
    status = "現行" if is_active(c) else "已廢止"
    eff = c.metadata.get("effective_date", "未標示")
    return f"[文件ID: {c.doc_id}]【狀態: {status}】【生效日: {eff}】"


def build_prompt(question: str, hits: list[tuple[Chunk, float]], version_filter: str = "off") -> list[dict]:
    annotate = version_filter == "annotate"
    context = "\n\n".join(f"{_ref_header(c, annotate)}\n{c.text}" for c, _ in hits)
    user = f"【參考資料】\n{context}\n\n【問題】\n{question}"
    system = SYSTEM_PROMPT + (VERSION_RULE if annotate else "")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


@dataclass
class RAGResult:
    question: str
    answer: str
    hits: list[tuple[Chunk, float]]
    timings: dict = field(default_factory=dict)

    @property
    def retrieved_doc_ids(self) -> list[str]:
        """依排名去重後的文件 ID，評估 Recall / MRR 用。"""
        seen: list[str] = []
        for c, _ in self.hits:
            if c.doc_id not in seen:
                seen.append(c.doc_id)
        return seen


def build_index(cfg: Config, client: OllamaClient) -> VectorStore:
    docs = load_documents(cfg.docs_dir)
    chunks = chunk_documents(docs, cfg.chunk_size, cfg.chunk_overlap, cfg.chunker)
    vectors = client.embed(cfg.embed_model, [c.text for c in chunks])
    meta = {
        "embed_model": cfg.embed_model,
        "chunker": cfg.chunker,
        "chunk_size": cfg.chunk_size,
        "chunk_overlap": cfg.chunk_overlap,
        "num_docs": len(docs),
        "num_chunks": len(chunks),
    }
    return VectorStore(chunks, vectors, meta)


class NaiveRAG:
    def __init__(self, cfg: Config, client: OllamaClient, store: VectorStore):
        if store.meta.get("embed_model") not in (None, cfg.embed_model):
            raise ValueError(
                f"索引是用 {store.meta['embed_model']} 建的，查詢卻用 {cfg.embed_model}；"
                "向量空間不同無法比較，請重建索引。"
            )
        if cfg.version_filter not in VERSION_FILTERS:
            raise ValueError(f"version_filter 必須是 {VERSION_FILTERS} 之一，收到 {cfg.version_filter!r}")
        self.cfg, self.client, self.store = cfg, client, store

    def retrieve(self, question: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        qvec = self.client.embed(self.cfg.embed_model, [question])[0]
        where = is_active if self.cfg.version_filter == "exclude" else None
        return self.store.search(qvec, k or self.cfg.top_k, where=where)

    def ask(self, question: str) -> RAGResult:
        t0 = time.perf_counter()
        hits = self.retrieve(question)
        t1 = time.perf_counter()
        answer = self.client.chat(self.cfg.chat_model, build_prompt(question, hits, self.cfg.version_filter), self.cfg.temperature)
        t2 = time.perf_counter()
        return RAGResult(question, answer, hits, {"retrieve_s": t1 - t0, "generate_s": t2 - t1})
