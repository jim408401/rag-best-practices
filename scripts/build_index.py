"""建立向量索引：讀文件 → 切塊 → embedding → 存檔。

用法：
    uv run python -m scripts.build_index
    uv run python -m scripts.build_index --embed-model bge-m3 --chunk-size 300 --chunk-overlap 50
    uv run python -m scripts.build_index --chunker markdown      # 第 2.1 步：結構化切塊
"""

from __future__ import annotations

import argparse
import time

from rag.chunker import CHUNKERS
from rag.config import Config
from rag.llm import OllamaClient
from rag.pipeline import build_index


def main() -> None:
    cfg = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embed-model", default=cfg.embed_model)
    p.add_argument("--chunker", choices=CHUNKERS, default=cfg.chunker, help="切塊策略")
    p.add_argument("--chunk-size", type=int, default=cfg.chunk_size)
    p.add_argument("--chunk-overlap", type=int, default=cfg.chunk_overlap)
    args = p.parse_args()
    cfg.embed_model, cfg.chunk_size, cfg.chunk_overlap = args.embed_model, args.chunk_size, args.chunk_overlap
    cfg.chunker = args.chunker

    client = OllamaClient(cfg.ollama_url)
    t0 = time.perf_counter()
    store = build_index(cfg, client)
    store.save(cfg.index_dir)
    m = store.meta
    print(f"完成：{m['num_docs']} 份文件 → {m['num_chunks']} 個 chunk，"
          f"切塊={m['chunker']}，embedding={m['embed_model']}，耗時 {time.perf_counter() - t0:.1f}s，存於 {cfg.index_dir}")


if __name__ == "__main__":
    main()
