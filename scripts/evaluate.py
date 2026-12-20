"""在評估集上跑完整 RAG，輸出檢索與生成指標。

用法：
    uv run python -m scripts.evaluate --model gemma4:e4b --name baseline
    uv run python -m scripts.evaluate --model gemma4:e4b --retrieval-only   # 只算檢索指標，幾秒鐘跑完
    uv run python -m scripts.evaluate --rejudge results/baseline.json --name baseline-judge-v2
        # 沿用舊結果的答案，只用新版評審重新打分（不重跑檢索與生成，省一半以上時間）

結果存到 results/<name>.json，並印出可以直接貼進 README 的 Markdown 表格列。
建議：評審模型（--judge-model）與評審版本固定，不同實驗之間的分數才可比較。
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from rag.config import Config
from rag.evaluation import (JUDGE_PROMPT, JUDGE_VERSION, evidence_metrics, is_refusal, load_qa, parse_judge,
                            retrieval_metrics, summarize)
from rag.llm import OllamaClient
from rag.pipeline import MULTI_HOP_MODES, VERSION_FILTERS, NaiveRAG
from rag.vector_store import VectorStore


def judge(client: OllamaClient, model: str, question: str, reference: str, answer: str) -> tuple[bool, str]:
    prompt = JUDGE_PROMPT.format(question=question, reference=reference, answer=answer)
    raw = client.chat(model, [{"role": "user", "content": prompt}], temperature=0.0)
    return parse_judge(raw)


def select_items(items, args):
    """--tags / --ids 只跑部分題目；--limit 最後再截斷。"""
    if args.tags:
        want = set(args.tags.split(","))
        items = [q for q in items if want & set(q.tags) or q.type in want]
    if args.ids:
        want = set(args.ids.split(","))
        items = [q for q in items if q.id in want]
    return items[: args.limit]


def run_eval(args, cfg: Config, client: OllamaClient) -> tuple[list[dict], dict]:
    store = VectorStore.load(cfg.index_dir)
    cfg.embed_model = store.meta.get("embed_model", cfg.embed_model)
    rag = NaiveRAG(cfg, client, store)

    items = select_items(load_qa(cfg.eval_file), args)
    rows = []
    for n, item in enumerate(items, 1):
        t0 = time.perf_counter()
        if args.retrieval_only:
            hits = rag.retrieve(item.question)
            answer = ""
            retrieved = list(dict.fromkeys(c.doc_id for c, _ in hits))
        else:
            res = rag.ask(item.question)
            answer, retrieved, hits = res.answer, res.retrieved_doc_ids, res.hits
        latency = time.perf_counter() - t0  # 只算 RAG 本身，不含評審時間

        if args.retrieval_only:
            verdict, reason = False, "retrieval-only"
        else:
            verdict, reason = judge(client, args.judge_model, item.question, item.answer, answer)

        row = {
            "id": item.id, "type": item.type, "tags": item.tags, "question": item.question,
            "reference": item.answer, "answer": answer, "gold": item.sources,
            "retrieved": retrieved, "retrieved_chunks": [c.chunk_id for c, _ in hits],
            "queries": list(rag.last_queries),
            "correct": verdict, "judge_reason": reason,
            "refused": is_refusal(answer), "latency_s": round(latency, 3),
            **retrieval_metrics(retrieved, item.sources),
            **evidence_metrics([c.text for c, _ in hits], item.evidence),
        }
        rows.append(row)
        mark = "✅" if verdict else ("·" if args.retrieval_only else "❌")
        print(f"[{n:>2}/{len(items)}] {mark} hit={row['hit']:.0f} {item.id} {item.question[:30]}")
    return rows, {**cfg.to_dict(), "eval_set": cfg.eval_file.stem, "index": store.meta}


def run_rejudge(args, client: OllamaClient) -> tuple[list[dict], dict]:
    old = json.loads(Path(args.rejudge).read_text(encoding="utf-8"))
    rows = old["rows"][: args.limit]
    changed = 0
    for n, row in enumerate(rows, 1):
        before = row["correct"]
        row["correct"], row["judge_reason"] = judge(
            client, args.judge_model, row["question"], row["reference"], row["answer"])
        changed += before != row["correct"]
        flip = f"（{'❌→✅' if row['correct'] else '✅→❌'}）" if before != row["correct"] else ""
        print(f"[{n:>2}/{len(rows)}] {'✅' if row['correct'] else '❌'} {row['id']} {row['question'][:30]} {flip}")
    print(f"\n與原評分不同的題數：{changed}")
    return rows, {**old["config"], "rejudged_from": str(args.rejudge)}


def main() -> None:
    cfg = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=cfg.chat_model, help="被評估的對話模型")
    p.add_argument("--judge-model", help="評審模型，預設與 --model 相同")
    p.add_argument("--top-k", type=int, default=cfg.top_k)
    p.add_argument("--version-filter", choices=VERSION_FILTERS, default=cfg.version_filter,
                   help="已廢止文件的處理方式：off / exclude（檢索排除）/ annotate（prompt 標示）")
    p.add_argument("--name", default="baseline", help="實驗名稱（結果檔名）")
    p.add_argument("--multi-hop", choices=MULTI_HOP_MODES, default=cfg.multi_hop,
                   help="多跳檢索：off / decompose（LLM 拆子問題、分別檢索、RRF 合併）")
    p.add_argument("--multi-hop-k", type=int, default=cfg.multi_hop_k, help="多跳合併後送給模型的段數")
    p.add_argument("--limit", type=int, help="只跑前 N 題（快速檢查用）")
    p.add_argument("--tags", help="只跑含這些標籤或題型的題目，逗號分隔，例如 version 或 multi,table")
    p.add_argument("--ids", help="只跑指定題號，逗號分隔，例如 q01,q17")
    p.add_argument("--retrieval-only", action="store_true", help="只評估檢索，不呼叫 LLM 生成")
    p.add_argument("--rejudge", metavar="RESULT_JSON", help="沿用既有結果的答案，只重新評分")
    args = p.parse_args()

    client = OllamaClient(cfg.ollama_url)
    cfg.chat_model, cfg.top_k, cfg.version_filter = args.model, args.top_k, args.version_filter
    cfg.multi_hop, cfg.multi_hop_k = args.multi_hop, args.multi_hop_k

    if args.rejudge:
        old_model = json.loads(Path(args.rejudge).read_text(encoding="utf-8"))["config"].get("chat_model")
        args.judge_model = args.judge_model or old_model or args.model
        rows, config = run_rejudge(args, client)
    else:
        args.judge_model = args.judge_model or args.model
        rows, config = run_eval(args, cfg, client)

    summary = summarize(rows)
    if args.retrieval_only:
        for k in [k for k in summary if k.startswith(("accuracy", "refusal"))]:
            summary[k] = None
        for v in summary.get("by_tag", {}).values():
            v["accuracy"] = None
    if args.rejudge:  # 重新評分只改正確率；舊結果沒有的檢索指標維持原樣
        summary = {**json.loads(Path(args.rejudge).read_text(encoding="utf-8"))["summary"],
                   **{k: v for k, v in summary.items() if k.startswith(("accuracy", "refusal")) or k == "n"}}

    out = {
        "name": args.name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config": {**config, "judge_model": args.judge_model, "judge_version": JUDGE_VERSION},
        "summary": summary,
        "rows": rows,
    }
    cfg.results_dir.mkdir(exist_ok=True)
    path = cfg.results_dir / f"{args.name}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Summary ===")
    for k, v in summary.items():
        if k != "by_tag":
            print(f"{k:>22}: {v}")
    if summary.get("by_tag"):
        print("\n=== 依題目標籤 ===")
        for tag, v in summary["by_tag"].items():
            print(f"{tag:>12}（{v['n']:>2} 題）正確率 {v['accuracy']}  證據完整 {v['evidence_full']}")
    fmt = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    g = summary.get
    ci = g("accuracy_ci95")
    acc = fmt(g("accuracy")) + (f" ({ci[0]:.2f}–{ci[1]:.2f})" if ci and g("accuracy") is not None else "")
    print("\n| 實驗 | Hit@1 | Hit@k | 證據召回 | 證據完整 | MRR | Accuracy (95% CI) | 多跳 | 拒答 | 延遲(s) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    print(f"| {args.name} | {fmt(g('hit@1'))} | {fmt(g('hit@k'))} | {fmt(g('evidence_recall'))} "
          f"| {fmt(g('evidence_full'))} | {fmt(g('mrr'))} | {acc} | {fmt(g('accuracy_multi'))} "
          f"| {fmt(g('refusal_acc'))} | {fmt(g('avg_latency_s'))} |")
    print(f"\n詳細結果：{path}")


if __name__ == "__main__":
    main()
