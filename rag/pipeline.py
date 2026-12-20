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
MULTI_HOP_MODES = ("off", "decompose")
RRF_K = 60  # Reciprocal Rank Fusion 的平滑常數，論文與業界慣用 60

DECOMPOSE_PROMPT = """你是搜尋助理。使用者的問題可能需要查好幾份公司文件才能回答。
請把問題拆成「可以各自單獨查詢」的子問題，每個子問題只問一件事。

規則：
1. 如果問題只需要查一件事，就只輸出原問題。
2. 最多 3 個子問題。
3. 問題裡的職稱、人名、專有名詞若需要先查出對應的職級、部門或定義，要獨立成一個子問題。
   例如「資深工程師國內出差住宿上限」→ ["資深工程師是什麼職級", "國內出差住宿費上限依職級的規定"]
4. 只輸出 JSON 陣列，不要任何其他文字。

問題：{question}"""


def parse_subqueries(text: str, question: str, limit: int = 3) -> list[str]:
    """從 LLM 回覆中取出 JSON 陣列；解析失敗就退回原問題，確保永遠不會比 baseline 少查。"""
    import json
    import re

    m = re.search(r"\[.*\]", text, re.S)
    subs: list[str] = []
    if m:
        try:
            subs = [str(x).strip() for x in json.loads(m.group(0)) if str(x).strip()]
        except (json.JSONDecodeError, TypeError):
            subs = []
    # 原問題永遠排第一個：單跳題拆不出東西時，結果就和 baseline 一樣
    queries = [question] + [q for q in subs if q != question]
    return queries[: limit + 1]


def rrf_merge(result_lists: list[list[tuple[Chunk, float]]], k: int) -> list[tuple[Chunk, float]]:
    """Reciprocal Rank Fusion：每個 chunk 的分數 = Σ 1 / (60 + 它在各清單的名次)。

    只看名次、不看原始分數，所以不同查詢的相似度不必在同一個尺度上。
    在多份清單都排前面的 chunk 會勝出；只在一份清單出現的也有機會進來。
    回傳的分數保留該 chunk 的最高餘弦相似度，方便介面顯示。
    """
    fused: dict[str, float] = {}
    best: dict[str, tuple[Chunk, float]] = {}
    for hits in result_lists:
        for rank, (chunk, sim) in enumerate(hits, 1):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
            if chunk.chunk_id not in best or sim > best[chunk.chunk_id][1]:
                best[chunk.chunk_id] = (chunk, sim)
    order = sorted(fused, key=lambda cid: -fused[cid])[:k]
    return [best[cid] for cid in order]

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
    queries: list[str] = field(default_factory=list)  # 實際拿去檢索的查詢（多跳時含子問題）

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
        if cfg.multi_hop not in MULTI_HOP_MODES:
            raise ValueError(f"multi_hop 必須是 {MULTI_HOP_MODES} 之一，收到 {cfg.multi_hop!r}")
        self.last_queries: list[str] = []
        if cfg.version_filter not in VERSION_FILTERS:
            raise ValueError(f"version_filter 必須是 {VERSION_FILTERS} 之一，收到 {cfg.version_filter!r}")
        self.cfg, self.client, self.store = cfg, client, store

    def decompose(self, question: str) -> list[str]:
        prompt = [{"role": "user", "content": DECOMPOSE_PROMPT.format(question=question)}]
        reply = self.client.chat(self.cfg.chat_model, prompt, 0.0)
        return parse_subqueries(reply, question)

    def retrieve(self, question: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        where = is_active if self.cfg.version_filter == "exclude" else None
        if self.cfg.multi_hop != "decompose":
            self.last_queries = [question]
            qvec = self.client.embed(self.cfg.embed_model, [question])[0]
            return self.store.search(qvec, k or self.cfg.top_k, where=where)

        # 多跳：拆成子問題 → 一次批次 embed → 每個子問題各取 top_k → RRF 合併
        self.last_queries = self.decompose(question)
        qvecs = self.client.embed(self.cfg.embed_model, self.last_queries)
        lists = [self.store.search(v, self.cfg.top_k, where=where) for v in qvecs]
        return rrf_merge(lists, k or self.cfg.multi_hop_k)

    def ask(self, question: str) -> RAGResult:
        t0 = time.perf_counter()
        hits = self.retrieve(question)
        t1 = time.perf_counter()
        answer = self.client.chat(self.cfg.chat_model, build_prompt(question, hits, self.cfg.version_filter), self.cfg.temperature)
        t2 = time.perf_counter()
        return RAGResult(question, answer, hits, {"retrieve_s": t1 - t0, "generate_s": t2 - t1},
                         list(self.last_queries))
