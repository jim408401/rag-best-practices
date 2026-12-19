"""評估：把「感覺變好了」變成「數字變好了」。

檢索指標（只算有答案的題目）：
- Hit@k   ：前 k 筆中至少有一份正確文件的比例。檢索「有沒有找到」。
- Hit@1   ：第 1 筆就是正確文件的比例。比 Hit@k 嚴格，語料小時 Hit@k 容易滿分。
- Recall@k：正確文件被找回的比例；多跳題需要 2 份以上文件，這個指標才看得出差異。
- MRR     ：第一份正確文件排名的倒數平均（第 1 名=1、第 2 名=0.5…）。檢索「排得好不好」。
- 證據召回率（evidence recall）：標註的「證據句」有幾成出現在檢索到的 chunk 裡。
  文件層級指標只要撈到同一份文件的「任何一塊」就算對；證據召回率要求撈到「含答案的那一塊」，
  所以能看出切塊與排序的差異（例如 q42 表格被切斷時，文件有撈到、證據卻不完整）。
- 證據完整率：所有證據句都被撈到的題目比例 ＝ 「context 足以回答」的比例。

生成指標：
- Accuracy：用 LLM 當評審（LLM-as-a-judge），比對模型答案與標準答案是否一致。
- 拒答正確率：無答案題中，模型有沒有老實說「無法回答」，而不是幻覺編造。

統計：
- Accuracy 附 Wilson 95% 信賴區間。52 題時區間寬度約 ±10 個百分點，小於這個幅度的差異不能當成進步。
- 兩個實驗的比較請用 `scripts.compare`（McNemar 檢定，見 mcnemar_p）。
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

# 評審 prompt 版本。改 prompt 就要改版本號，並記錄在結果檔裡：
# 不同版本評審打出來的分數不能直接比較。
JUDGE_VERSION = "v2"

# v1 的問題（見 docs/01-naive-rag.md §9）：評審把標準答案裡的「補充說明」也當成必要事實，
# 52 題中有 10 題答案其實正確卻被判錯。v2 改成只檢查「問題實際問到的事」。
JUDGE_PROMPT = """你是公正的閱卷老師。請判斷「模型答案」是否正確回答了「問題」，以「標準答案」作為事實依據。

評分原則：
1. 只檢查問題「實際問到」的事。標準答案可能附帶補充說明（例如申請系統名稱、額外條件），模型沒提到這些補充不算錯。
2. 問題明確問了多個項目時（例如「SLA 和 API 上限是多少」），每一項都必須答對。
3. 數字、日期、天數、名稱等關鍵事實必須與標準答案一致；與標準答案矛盾就是錯誤。
4. 如果標準答案是「無法回答」，只有當模型明確表示資料中找不到或無法回答時才算正確。
5. 如果標準答案有明確答案，模型卻說「無法回答」或「資料中沒有」，判定為錯誤。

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
    evidence: list[str] = field(default_factory=list)  # 原文中能支持答案的關鍵句（逐字）
    tags: list[str] = field(default_factory=list)  # table / version / conflict / temporal / paraphrase / distractor / numeric


def load_qa(path: Path) -> list[QAItem]:
    with open(path, encoding="utf-8") as f:
        return [QAItem(**json.loads(line)) for line in f if line.strip()]


def retrieval_metrics(retrieved: list[str], gold: list[str]) -> dict:
    gold_set = set(gold)
    hit = any(d in gold_set for d in retrieved)
    recall = len(gold_set & set(retrieved)) / len(gold_set) if gold_set else 0.0
    rr = next((1.0 / (i + 1) for i, d in enumerate(retrieved) if d in gold_set), 0.0)
    hit1 = float(bool(retrieved) and retrieved[0] in gold_set)
    return {"hit": float(hit), "hit1": hit1, "recall": recall, "rr": rr}


def evidence_metrics(chunk_texts: list[str], evidence: list[str]) -> dict:
    """證據句有幾成出現在檢索到的 chunk 中（逐字比對，忽略空白差異）。"""
    if not evidence:
        return {"evidence_recall": None, "evidence_full": None}
    norm = lambda t: re.sub(r"\s+", "", t)  # noqa: E731
    context = [norm(t) for t in chunk_texts]
    found = [any(norm(e) in c for c in context) for e in evidence]
    return {"evidence_recall": sum(found) / len(found), "evidence_full": float(all(found))}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """比例的 Wilson 信賴區間：樣本少時比「p ± 1.96·sqrt(p(1-p)/n)」可靠，不會超出 0–1。"""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(center - half, 4), round(center + half, 4))


def mcnemar_p(b: int, c: int) -> float:
    """McNemar 精確檢定（雙尾）：同一批題目上比較兩個系統。

    b = A 對 B 錯的題數，c = A 錯 B 對的題數。兩邊都對或都錯的題目不提供資訊。
    虛無假設：兩個系統一樣好 → 每一題「翻轉」往哪邊翻的機率各半，b ~ Binomial(b+c, 0.5)。
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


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
    n_correct = sum(bool(r["correct"]) for r in rows)
    with_ev = [r for r in answerable if r.get("evidence_recall") is not None]
    summary = {
        "n": len(rows),
        "hit@k": mean(r["hit"] for r in answerable),
        "hit@1": mean(r["hit1"] for r in answerable if "hit1" in r),
        "evidence_recall": mean(r["evidence_recall"] for r in with_ev),
        "evidence_full": mean(r["evidence_full"] for r in with_ev),
        "recall@k": mean(r["recall"] for r in answerable),
        "mrr": mean(r["rr"] for r in answerable),
        "accuracy": mean(float(r["correct"]) for r in rows),
        "accuracy_ci95": wilson_ci(n_correct, len(rows)),
        "refusal_acc": mean(float(r["correct"]) for r in unanswerable),
        "avg_latency_s": mean(r["latency_s"] for r in rows),
    }
    for t in ("single", "multi", "unanswerable"):
        subset = [r for r in rows if r["type"] == t]
        summary[f"accuracy_{t}"] = mean(float(r["correct"]) for r in subset)
    tags = sorted({t for r in rows for t in r.get("tags", [])})
    summary["by_tag"] = {
        t: {
            "n": len(sub := [r for r in rows if t in r.get("tags", [])]),
            "accuracy": mean(float(r["correct"]) for r in sub),
            "evidence_full": mean(r["evidence_full"] for r in sub if r.get("evidence_full") is not None),
        }
        for t in tags
    }
    return summary
