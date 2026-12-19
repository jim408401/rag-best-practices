"""評估：把「感覺變好了」變成「數字變好了」。

檢索指標（只算有答案的題目）：
- Hit@k   ：前 k 筆中至少有一份正確文件的比例。檢索「有沒有找到」。
- Recall@k：正確文件被找回的比例；多跳題需要 2 份以上文件，這個指標才看得出差異。
- MRR     ：第一份正確文件排名的倒數平均（第 1 名=1、第 2 名=0.5…）。檢索「排得好不好」。

生成指標：
- Accuracy：用 LLM 當評審（LLM-as-a-judge），比對模型答案與標準答案是否一致。
- 拒答正確率：無答案題中，模型有沒有老實說「無法回答」，而不是幻覺編造。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

JUDGE_PROMPT = """你是嚴格的閱卷老師。請判斷「模型答案」是否正確回答了「問題」，以「標準答案」為準。
- 關鍵事實（數字、日期、名稱、條件）必須與標準答案一致；多寫無關但不矛盾的內容可以接受。
- 如果標準答案是「無法回答」，那麼只有當模型答案明確表示資料中找不到或無法回答時才算正確。
- 如果模型答案含糊、遺漏關鍵事實或與標準答案矛盾，判定為錯誤。

問題：{question}
標準答案：{reference}
模型答案：{answer}

只輸出一行 JSON：{{"correct": true 或 false, "reason": "一句話理由"}}"""

REFUSAL_PATTERN = re.compile(r"無法回答|找不到|沒有(相關)?(資料|資訊|提到)|未提及|不知道")


@dataclass
class QAItem:
    id: str
    question: str
    answer: str
    sources: list[str]
    type: str  # single | multi | unanswerable


def load_qa(path: Path) -> list[QAItem]:
    with open(path, encoding="utf-8") as f:
        return [QAItem(**json.loads(line)) for line in f if line.strip()]


def retrieval_metrics(retrieved: list[str], gold: list[str]) -> dict:
    gold_set = set(gold)
    hit = any(d in gold_set for d in retrieved)
    recall = len(gold_set & set(retrieved)) / len(gold_set) if gold_set else 0.0
    rr = next((1.0 / (i + 1) for i, d in enumerate(retrieved) if d in gold_set), 0.0)
    return {"hit": float(hit), "recall": recall, "rr": rr}


def parse_judge(raw: str) -> tuple[bool, str]:
    """容錯解析評審輸出：小模型常在 JSON 外多講話，抓第一個 {...} 即可。"""
    m = re.search(r"\{.*?\}", raw, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            return bool(data.get("correct")), str(data.get("reason", ""))
        except json.JSONDecodeError:
            pass
    return ("true" in raw.lower() and "false" not in raw.lower()), raw.strip()[:200]


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL_PATTERN.search(answer))


def summarize(rows: list[dict]) -> dict:
    def mean(xs):
        xs = list(xs)
        return round(sum(xs) / len(xs), 4) if xs else None

    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]
    summary = {
        "n": len(rows),
        "hit@k": mean(r["hit"] for r in answerable),
        "recall@k": mean(r["recall"] for r in answerable),
        "mrr": mean(r["rr"] for r in answerable),
        "accuracy": mean(float(r["correct"]) for r in rows),
        "refusal_acc": mean(float(r["correct"]) for r in unanswerable),
        "avg_latency_s": mean(r["latency_s"] for r in rows),
    }
    for t in ("single", "multi", "unanswerable"):
        subset = [r for r in rows if r["type"] == t]
        summary[f"accuracy_{t}"] = mean(float(r["correct"]) for r in subset)
    return summary
