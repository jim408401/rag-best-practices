"""比較兩個實驗：指標差異 + McNemar 顯著性檢定 + 翻轉的題目。

用法：
    uv run python -m scripts.compare results/baseline.json results/markdown-chunking.json

為什麼不能只看正確率差幾分？
52 題時，正確率的 95% 信賴區間大約是 ±10 個百分點。差 4 分可能只是模型這次措辭不同、
評審這次判比較鬆。McNemar 檢定只看「同一題、兩邊結果不同」的題目：如果新方法真的比較好，
「舊錯新對」應該明顯多於「舊對新錯」。p < 0.05 才比較有把握說是真的進步。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag.evaluation import mcnemar_p

METRICS = [
    ("accuracy", "正確率"), ("accuracy_single", "單跳"), ("accuracy_multi", "多跳"),
    ("refusal_acc", "拒答"), ("hit@1", "Hit@1"), ("hit@k", "Hit@k"), ("mrr", "MRR"),
    ("evidence_recall", "證據召回"), ("evidence_full", "證據完整"), ("avg_latency_s", "延遲(s)"),
]


def eval_set(run: dict) -> str:
    return run["config"].get("eval_set") or Path(run["config"].get("eval_file", "qa.jsonl")).stem


def paired(a: dict, b: dict, key: str) -> tuple[int, int, list, list]:
    """回傳 (A 對 B 錯, A 錯 B 對, 變好的題, 變差的題)。"""
    ra = {r["id"]: r for r in a["rows"]}
    worse, better = [], []
    for r in b["rows"]:
        old = ra.get(r["id"])
        if old is None or old.get(key) is None or r.get(key) is None:
            continue
        if bool(old[key]) and not bool(r[key]):
            worse.append(r)
        elif not bool(old[key]) and bool(r[key]):
            better.append(r)
    return len(worse), len(better), better, worse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", help="基準實驗的結果檔")
    p.add_argument("b", help="新實驗的結果檔")
    args = p.parse_args()
    a, b = (json.loads(Path(x).read_text(encoding="utf-8")) for x in (args.a, args.b))

    if eval_set(a) != eval_set(b):
        print(f"⚠️  兩個實驗用的是不同評估集（{eval_set(a)} vs {eval_set(b)}），分數不能直接比較。\n")

    print(f"| 指標 | {a['name']} | {b['name']} | 差異 |\n|---|---|---|---|")
    for key, label in METRICS:
        va, vb = a["summary"].get(key), b["summary"].get(key)
        if va is None and vb is None:
            continue
        diff = "–" if va is None or vb is None else f"{vb - va:+.3f}"
        f = lambda v: "–" if v is None else f"{v:.3f}"  # noqa: E731
        print(f"| {label} | {f(va)} | {f(vb)} | {diff} |")

    for key, label in [("correct", "正確率"), ("evidence_full", "證據完整")]:
        n_worse, n_better, better, worse = paired(a, b, key)
        if n_worse + n_better == 0 and not any(r.get(key) is not None for r in b["rows"]):
            continue
        pv = mcnemar_p(n_worse, n_better)
        verdict = "顯著（p < 0.05）" if pv < 0.05 else "不顯著，可能只是雜訊"
        print(f"\n### {label}：McNemar 檢定\n由錯變對 {n_better} 題、由對變錯 {n_worse} 題 → p = {pv:.3f}，{verdict}")
        for tag, rows in (("🆙", better), ("🔻", worse)):
            for r in rows:
                print(f"  {tag} {r['id']} [{r['type']}] {r['question']}")


if __name__ == "__main__":
    main()
