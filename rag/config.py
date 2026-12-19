"""集中管理所有可調參數。

每一個後續策略（語意切塊、混合檢索、Reranker…）都會在這裡新增參數，
讓「一次只改一個變因」變得容易追蹤：比較兩次實驗時，只要 diff 這個設定即可。
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    # --- 資料位置 ---
    docs_dir: Path = ROOT / "data" / "docs"
    index_dir: Path = field(default_factory=lambda: Path(os.getenv("RAG_INDEX_DIR", ROOT / "index")))
    eval_file: Path = ROOT / "data" / "eval" / "qa.jsonl"
    results_dir: Path = field(default_factory=lambda: Path(os.getenv("RAG_RESULTS_DIR", ROOT / "results")))

    # --- Ollama ---
    ollama_url: str = field(default_factory=lambda: os.getenv("OLLAMA_URL", "http://localhost:11434"))
    embed_model: str = field(default_factory=lambda: os.getenv("RAG_EMBED_MODEL", "bge-m3"))
    chat_model: str = field(default_factory=lambda: os.getenv("RAG_CHAT_MODEL", "qwen2.5:7b"))
    temperature: float = 0.0  # 評估時固定為 0，讓結果可重現

    # --- 切塊（Naive：固定字數 + 重疊）---
    chunk_size: int = 300
    chunk_overlap: int = 50

    # --- 檢索 ---
    top_k: int = 3

    def to_dict(self) -> dict:
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}
