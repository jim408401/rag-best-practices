"""互動式問答 CLI，可選擇 Ollama 模型。

用法：
    uv run python -m scripts.ask                      # 從本機已安裝的模型中選一個
    uv run python -m scripts.ask --model gemma4:e4b   # 直接指定
    uv run python -m scripts.ask -q "特休怎麼算？"     # 問一題就結束

互動模式指令：/model 換模型、/sources 切換是否顯示檢索片段、/exit 離開
"""

from __future__ import annotations

import argparse
import sys

from rag.config import Config
from rag.llm import OllamaClient, OllamaError
from rag.pipeline import NaiveRAG
from rag.vector_store import VectorStore


def choose_model(client: OllamaClient, embed_model: str, current: str | None = None) -> str:
    models = [m for m in client.list_models() if not m.startswith(embed_model.split(":")[0])]
    if not models:
        sys.exit("本機沒有可用的對話模型，請先 `ollama pull gemma4:e4b`")
    print("\n可用的對話模型：")
    for i, m in enumerate(models, 1):
        mark = " (目前)" if m == current else ""
        print(f"  {i}. {m}{mark}")
    while True:
        raw = input(f"請選擇 [1-{len(models)}]：").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(models):
            return models[int(raw) - 1]
        if raw in models:
            return raw


def show(result, show_sources: bool) -> None:
    print(f"\n{result.answer}\n")
    if show_sources:
        for c, score in result.hits:
            preview = c.text[:80].replace("\n", " ")
            print(f"  · {score:.3f}  {c.chunk_id}  {preview}…")
    t = result.timings
    print(f"  (檢索 {t['retrieve_s']*1000:.0f} ms，生成 {t['generate_s']:.1f} s)\n")


def main() -> None:
    cfg = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="對話模型；省略則互動選擇")
    p.add_argument("--top-k", type=int, default=cfg.top_k)
    p.add_argument("-q", "--question", help="只問一題")
    p.add_argument("--sources", action="store_true", help="顯示檢索到的片段")
    args = p.parse_args()

    client = OllamaClient(cfg.ollama_url)
    try:
        store = VectorStore.load(cfg.index_dir)
        cfg.embed_model = store.meta.get("embed_model", cfg.embed_model)
        cfg.top_k = args.top_k
        cfg.chat_model = args.model or choose_model(client, cfg.embed_model)
        rag = NaiveRAG(cfg, client, store)

        if args.question:
            show(rag.ask(args.question), args.sources)
            return

        print(f"\n使用模型 {cfg.chat_model}，輸入 /model 換模型、/sources 顯示來源、/exit 離開")
        show_sources = args.sources
        while True:
            try:
                q = input("❓ ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                continue
            if q in ("/exit", "/quit"):
                break
            if q == "/model":
                cfg.chat_model = choose_model(client, cfg.embed_model, cfg.chat_model)
                print(f"已切換為 {cfg.chat_model}")
                continue
            if q == "/sources":
                show_sources = not show_sources
                print(f"顯示來源：{'開' if show_sources else '關'}")
                continue
            show(rag.ask(q), show_sources)
    except (OllamaError, FileNotFoundError) as e:
        sys.exit(f"錯誤：{e}")


if __name__ == "__main__":
    main()
