"""手刻向量資料庫：numpy 矩陣 + 暴力餘弦相似度。

為什麼不直接用 FAISS / Chroma / Qdrant？
- 幾千個 chunk 以內，暴力搜尋只要幾毫秒，完全夠用。
- 手刻能看清楚「向量檢索」本質上只是：正規化 → 矩陣乘法 → 取前 k 大。
- 等資料量變大（十萬級以上）或需要 metadata 過濾、持久化、並發時，再換成真正的向量庫，屆時就知道它到底幫你省了什麼。
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunker import Chunk


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)


class VectorStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, meta: dict | None = None):
        if len(chunks) != len(vectors):
            raise ValueError("chunks 與 vectors 數量不一致")
        self.chunks = chunks
        # 先正規化，之後內積就等於餘弦相似度
        self.vectors = _normalize(np.asarray(vectors, dtype=np.float32))
        self.meta = meta or {}

    def search(self, query_vector, k: int, where=None) -> list[tuple[Chunk, float]]:
        """回傳最相似的 k 個 chunk。

        where：可選的過濾條件 (Chunk -> bool)。這是「前過濾」（pre-filter）：
        先把不符合條件的 chunk 分數設成 -inf 再取 top-k，所以一定能拿滿 k 筆合格結果。
        若改成「先取 top-k 再過濾」（post-filter），被濾掉幾筆就少幾筆，k 會不穩定。
        """
        q = _normalize(np.asarray(query_vector, dtype=np.float32))
        scores = self.vectors @ q
        if where is not None:
            mask = np.fromiter((bool(where(c)) for c in self.chunks), dtype=bool, count=len(self.chunks))
            scores = np.where(mask, scores, -np.inf)
            k = min(k, int(mask.sum()))
            if k == 0:
                return []
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self.vectors)
        with open(path / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        (path / "meta.json").write_text(json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        path = Path(path)
        if not (path / "vectors.npy").exists():
            raise FileNotFoundError(f"找不到索引 {path}，請先執行 uv run python -m scripts.build_index")
        vectors = np.load(path / "vectors.npy")
        with open(path / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        return cls(chunks, vectors, meta)
