"""在評估集上跑完整 RAG，輸出檢索與生成指標。

用法：
    uv run python -m scripts.evaluate --model gemma4:e4b --name baseline
    uv run python -m scripts.evaluate --model gemma4:e4b --retrieval-only   # 只算檢索指標，幾秒鐘跑完

結果存到 results/<name>.json，並印出可以直接貼進 README 的 Markdown 表格列。
建議：評審模型（--judge-model）固定使用同一個，不同實驗之間的分數才可比較。
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

from rag.config import Config
from rag.evaluation import JUDGE_PROMPT, is_refusal, load_qa, parse_judge, retrieval_metrics, summarize
from rag.llm import OllamaClient
from rag.pipeline import NaiveRAG
from rag.vector_store import VectorStore


def judge(client: OllamaClient, model: str, question: str, reference: str, answer: str) -> tuple[bool, str]:
    prompt = JUDGE_PROMPT.format(question=question, reference=reference, answer=answer)
    raw = client.chat(model, [{"role": "user", "content": prompt}], temperature=0.0)
    return parse_judge(raw)


def main() -> None:
    cfg = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=cfg.chat_model, help="被評估的對話模型")
    p.add_argument("--judge-model", help="評審模型，預設與 --model 相同")
    p.add_argument("--top-k", type=int, default=cfg.top_k)
    p.add_argument("--name", default="baseline", help="實驗名稱（結果檔名）")
    p.add_argument("--limit", type=int, help="只跑前 N 題（快速檢查用）")
    p.add_argument("--retrieval-only", action="store_true", help="只評估檢索，不呼叫 LLM 生成")
    args = p.parse_args()

    client = OllamaClient(cfg.ollama_url)
    store = VectorStore.load(cfg.index_dir)
    cfg.embed_model = store.meta.get("embed_model", cfg.embed_model)
    cfg.chat_model, cfg.top_k = args.model, args.top_k
    judge_model = args.judge_model or args.model
    rag = NaiveRAG(cfg, client, store)

    items = load_qa(cfg.eval_file)[: args.limit]
    rows = []
    for n, item in enumerate(items, 1):
        t0 = time.perf_counter()
        if args.retrieval_only:
            hits = rag.retrieve(item.question)
            answer, verdict, reason = "", False, "retrieval-only"
            retrieved = list(dict.fromkeys(c.doc_id for c, _ in hits))
        else:
            res = rag.ask(item.question)
            answer, retrieved = res.answer, res.retrieved_doc_ids
            verdict, reason = judge(client, judge_model, item.question, item.answer, answer)
        latency = time.perf_counter() - t0

        row = {
            "id": item.id, "type": item.type, "question": item.question,
            "reference": item.answer, "answer": answer, "gold": item.sources,
            "retrieved": retrieved, "correct": verdict, "judge_reason": reason,
            "refused": is_refusal(answer), "latency_s": round(latency, 3),
            **retrieval_metrics(retrieved, item.sources),
        }
        rows.append(row)
        mark = "✅" if verdict else ("·" if args.retrieval_only else "❌")
        print(f"[{n:>2}/{len(items)}] {mark} hit={row['hit']:.0f} {item.id} {item.question[:30]}")

    summary = summarize(rows)
    if args.retrieval_only:
        for k in [k for k in summary if k.startswith(("accuracy", "refusal"))]:
            summary[k] = None

    out = {
        "name": args.name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config": {**cfg.to_dict(), "judge_model": judge_model, "index": store.meta},
        "summary": summary,
        "rows": rows,
    }
    cfg.results_dir.mkdir(exist_ok=True)
    path = cfg.results_dir / f"{args.name}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"{k:>22}: {v}")
    fmt = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    print("\n| 實驗 | Hit@k | Recall@k | MRR | Accuracy | 拒答正確率 | 平均延遲(s) |")
    print("|---|---|---|---|---|---|---|")
    print(f"| {args.name} | {fmt(summary['hit@k'])} | {fmt(summary['recall@k'])} | {fmt(summary['mrr'])} "
          f"| {fmt(summary['accuracy'])} | {fmt(summary['refusal_acc'])} | {fmt(summary['avg_latency_s'])} |")
    print(f"\n詳細結果：{path}")


if __name__ == "__main__":
    main()
