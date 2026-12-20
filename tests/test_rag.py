import json
import subprocess
import sys

import numpy as np
import pytest

from rag.chunker import chunk_documents, fixed_size_chunks, markdown_chunks, parse_sections
from rag.config import ROOT, Config
from rag.evaluation import (evidence_metrics, is_refusal, load_qa, mcnemar_p, parse_judge, retrieval_metrics,
                            summarize, wilson_ci)
from rag.llm import OllamaClient
from rag.loader import Document, load_documents, parse_front_matter
from rag.pipeline import NaiveRAG, build_index, build_prompt
from rag.vector_store import VectorStore

from . import fake_ollama


@pytest.fixture(scope="module")
def ollama():
    server, url = fake_ollama.start()
    yield url
    server.shutdown()


# ---------- loader ----------
def test_front_matter():
    meta, body = parse_front_matter("---\ntitle: 測試\naccess: internal\n---\n# 內文")
    assert meta == {"title": "測試", "access": "internal"}
    assert body == "# 內文"


def test_dataset_is_consistent():
    docs = {d.doc_id: d for d in load_documents(ROOT / "data" / "docs")}
    assert len(docs) >= 20
    for d in docs.values():
        assert {"title", "department", "access", "status"} <= d.metadata.keys(), d.doc_id
    items = load_qa(ROOT / "data" / "eval" / "qa_v2.jsonl")
    assert len({i.id for i in items}) == len(items)
    for item in items:
        assert item.type in {"single", "multi", "unanswerable"}
        assert all(s in docs for s in item.sources), item.id
        assert (item.type == "unanswerable") == (not item.sources)
        if item.type == "multi":
            assert len(item.sources) >= 2
        assert set(item.tags) <= {"table", "version", "conflict", "temporal", "paraphrase", "distractor", "numeric"}


# ---------- chunker ----------
def test_chunks_cover_text_with_overlap():
    doc = Document("d", "".join(str(i % 10) for i in range(1000)))
    chunks = fixed_size_chunks(doc, size=300, overlap=50)
    assert all(len(c.text) <= 300 for c in chunks)
    assert chunks[0].text[-50:] == chunks[1].text[:50]  # 重疊
    assert chunks[-1].text.endswith(doc.text[-10:])  # 沒有漏掉結尾
    assert [c.chunk_id for c in chunks[:2]] == ["d#0", "d#1"]


def test_chunker_rejects_bad_params():
    with pytest.raises(ValueError):
        fixed_size_chunks(Document("d", "abc"), size=100, overlap=100)


MD = """# 測試辦法

前言一段。

## 一、費用

| 職級 | 金額 |
|---|---|
| L1 | 100 |
| L2 | 200 |
| L3 | 300 |

說明文字。

## 二、其他

### 細則

- 第一條。
- 第二條。
"""


def test_parse_sections_keeps_heading_path_and_tables():
    sections = parse_sections(MD)
    paths = [p for p, _ in sections]
    assert paths == [["測試辦法"], ["測試辦法", "一、費用"], ["測試辦法", "二、其他", "細則"]]
    kinds = [b.kind for b in sections[1][1]]
    assert kinds == ["table", "paragraph"]


def test_markdown_chunks_add_context_and_never_cross_sections():
    chunks = markdown_chunks(Document("d", MD, {"title": "測試辦法"}), size=300)
    assert [c.text.splitlines()[0] for c in chunks] == ["《測試辦法》", "《測試辦法》 一、費用", "《測試辦法》 二、其他 > 細則"]
    assert "| L3 | 300 |" in chunks[1].text and "說明文字。" in chunks[1].text


def test_large_table_is_split_by_rows_with_header_repeated():
    chunks = markdown_chunks(Document("d", MD, {"title": "測試辦法"}), size=40)
    table_chunks = [c for c in chunks if "| L" in c.text]
    assert len(table_chunks) >= 2
    for c in table_chunks:
        assert "| 職級 | 金額 |" in c.text  # 每塊都帶表頭
    rows = [line for c in table_chunks for line in c.text.splitlines() if line.startswith("| L")]
    assert rows == ["| L1 | 100 |", "| L2 | 200 |", "| L3 | 300 |"]  # 不漏、不重複


def test_long_paragraph_splits_on_sentences():
    text = "# T\n\n" + "這是一句話。" * 30
    chunks = markdown_chunks(Document("d", text, {"title": "T"}), size=50)
    body = [c.text.split("\n", 1)[1] for c in chunks]
    assert all(b.endswith("。") for b in body)
    assert "".join(body) == "這是一句話。" * 30


def test_markdown_fixes_the_q42_table_split():
    """baseline 錯誤分析中的 q42：SLA 列必須和表頭在同一塊。"""
    docs = [d for d in load_documents(ROOT / "data" / "docs") if d.doc_id == "product-nebula-overview"]
    fixed = chunk_documents(docs, 300, 50, "fixed")
    md = chunk_documents(docs, 300, 50, "markdown")
    together = lambda cs: any("99.95%" in c.text and "| 項目 | Starter | Pro | Enterprise |" in c.text for c in cs)  # noqa: E731
    assert not together(fixed) and together(md)


def test_unknown_chunker():
    with pytest.raises(ValueError):
        chunk_documents([], 300, 50, "magic")


# ---------- vector store ----------
def test_vector_search_and_roundtrip(tmp_path):
    from rag.chunker import Chunk

    chunks = [Chunk(f"c{i}", f"d{i}", f"text {i}") for i in range(3)]
    store = VectorStore(chunks, np.array([[1, 0], [0, 1], [1, 1]]), {"embed_model": "x"})
    hits = store.search([1, 0.1], k=2)
    assert [c.chunk_id for c, _ in hits] == ["c0", "c2"]
    assert hits[0][1] > hits[1][1]

    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert loaded.meta == {"embed_model": "x"}
    assert [c.chunk_id for c, _ in loaded.search([0, 1], k=1)] == ["c1"]


# ---------- evaluation ----------
def test_retrieval_metrics():
    m = retrieval_metrics(["a", "b", "c"], ["b", "z"])
    assert m == {"hit": 1.0, "hit1": 0.0, "recall": 0.5, "rr": 0.5}
    assert retrieval_metrics(["b"], ["b"])["hit1"] == 1.0
    assert retrieval_metrics(["a"], ["z"])["rr"] == 0.0


def test_evidence_metrics():
    chunks = ["| 服務水準（SLA） | 無 |", "《產品》\n| 方案 | Pro |\n| SLA | 99.9% |"]
    m = evidence_metrics(chunks, ["| SLA | 99.9% |", "Enterprise 3,000 次"])
    assert m == {"evidence_recall": 0.5, "evidence_full": 0.0}
    assert evidence_metrics(chunks, [])["evidence_recall"] is None
    assert evidence_metrics(["每週最多 2\n天"], ["每週最多 2 天"])["evidence_full"] == 1.0  # 忽略空白差異


def test_every_answerable_question_has_findable_evidence():
    docs = {d.doc_id: d.text for d in load_documents(ROOT / "data" / "docs")}
    for item in load_qa(ROOT / "data" / "eval" / "qa_v2.jsonl"):
        if item.type == "unanswerable":
            continue
        assert item.evidence, item.id
        full = [docs[s] for s in item.sources]
        assert evidence_metrics(full, item.evidence)["evidence_full"] == 1.0, item.id


def test_statistics():
    lo, hi = wilson_ci(44, 52)
    assert 0.72 < lo < 0.75 and 0.91 < hi < 0.94
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(1, 1) == 1.0
    assert round(mcnemar_p(0, 6), 4) == 0.0312  # 6 題全部往同一邊翻 → 顯著
    assert mcnemar_p(1, 4) > 0.05  # 1 比 4 → 還不夠


def test_parse_judge_tolerates_noise():
    assert parse_judge('想了一下…\n{"correct": true, "reason": "一致"}') == (True, "一致")
    assert parse_judge('{"correct": false, "reason": "數字錯"}')[0] is False


def test_refusal_detection():
    assert is_refusal("根據現有資料無法回答。")
    assert not is_refusal("每年 14 天。")


def test_summary_splits_by_type():
    rows = [
        {"type": "single", "hit": 1, "recall": 1, "rr": 1, "correct": True, "latency_s": 1},
        {"type": "multi", "hit": 1, "recall": 0.5, "rr": 0.5, "correct": False, "latency_s": 3},
        {"type": "unanswerable", "hit": 0, "recall": 0, "rr": 0, "correct": True, "latency_s": 2},
    ]
    s = summarize(rows)
    assert s["recall@k"] == 0.75 and s["mrr"] == 0.75  # 無答案題不計入檢索指標
    assert s["refusal_acc"] == 1.0 and s["accuracy_multi"] == 0.0


# ---------- end-to-end with fake Ollama ----------
def test_pipeline_end_to_end(ollama, tmp_path):
    cfg = Config(ollama_url=ollama, embed_model="fake-embed", chat_model="fake-chat", index_dir=tmp_path)
    client = OllamaClient(ollama)
    assert "fake-chat:latest" in client.list_models()

    store = build_index(cfg, client)
    assert store.meta["num_chunks"] > store.meta["num_docs"]
    rag = NaiveRAG(cfg, client, store)
    res = rag.ask("VPN 錯誤代碼 E-1042 怎麼處理？")
    assert "it-vpn-guide" in res.retrieved_doc_ids
    assert len(res.hits) == cfg.top_k and res.answer


def test_embed_model_mismatch_is_rejected(ollama):
    from rag.chunker import Chunk

    store = VectorStore([Chunk("c", "d", "t")], np.ones((1, 4)), {"embed_model": "bge-m3"})
    with pytest.raises(ValueError):
        NaiveRAG(Config(embed_model="other"), OllamaClient(ollama), store)


def test_prompt_contains_sources():
    from rag.chunker import Chunk

    msgs = build_prompt("問題？", [(Chunk("a#0", "a", "內容 A"), 0.9)])
    assert msgs[0]["role"] == "system" and "無法回答" in msgs[0]["content"]
    assert "[文件ID: a]" in msgs[1]["content"] and "問題？" in msgs[1]["content"]


def test_scripts_run_against_fake_ollama(ollama, tmp_path):
    """真的用 CLI 跑 build_index → evaluate → ask，確認腳本可以串起來。"""
    env = {
        "OLLAMA_URL": ollama, "RAG_EMBED_MODEL": "fake-embed", "PATH": "/usr/bin:/bin",
        "RAG_INDEX_DIR": str(tmp_path / "idx"), "RAG_RESULTS_DIR": str(tmp_path / "res"),
    }

    def run(*args):
        return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, env=env,
                              capture_output=True, text=True, check=True).stdout

    assert "chunk" in run("scripts.build_index")
    out = run("scripts.evaluate", "--model", "fake-chat", "--name", "smoke", "--limit", "5")
    assert "| smoke |" in out
    result = json.loads((tmp_path / "res" / "smoke.json").read_text(encoding="utf-8"))
    assert len(result["rows"]) == 5 and result["summary"]["accuracy"] == 1.0
    assert "檢索" in run("scripts.ask", "--model", "fake-chat", "-q", "特休幾天？", "--sources")

    # 重新評分：沿用答案，只換評審
    out = run("scripts.evaluate", "--rejudge", str(tmp_path / "res" / "smoke.json"), "--name", "smoke-v2")
    rejudged = json.loads((tmp_path / "res" / "smoke-v2.json").read_text(encoding="utf-8"))
    assert [r["answer"] for r in rejudged["rows"]] == [r["answer"] for r in result["rows"]]
    assert rejudged["config"]["judge_version"] == "v2" and rejudged["config"]["judge_model"] == "fake-chat"
    assert result["config"]["eval_set"] == "qa_v2" and "evidence_recall" in result["summary"]
    assert "hit@k" in rejudged["summary"]  # 重新評分保留原本的檢索指標

    out = run("scripts.compare", str(tmp_path / "res" / "smoke.json"), str(tmp_path / "res" / "smoke-v2.json"))
    assert "McNemar" in out and "| 正確率 |" in out


# ---------- .env ----------
def test_dotenv_loader(tmp_path, monkeypatch):
    from rag.config import load_dotenv

    env = tmp_path / ".env"
    env.write_text('# 註解\nexport RAG_TOP_K=7\nRAG_CHAT_MODEL="llama3.2:3b"  # 行尾註解\nOLLAMA_URL=http://keep\n',
                   encoding="utf-8")
    monkeypatch.delenv("RAG_TOP_K", raising=False)
    monkeypatch.delenv("RAG_CHAT_MODEL", raising=False)
    monkeypatch.setenv("OLLAMA_URL", "http://already-set")
    load_dotenv(env)
    cfg = Config()
    assert cfg.top_k == 7 and cfg.chat_model == "llama3.2:3b"
    assert cfg.ollama_url == "http://already-set"  # 終端機環境變數優先於 .env


def test_relative_paths_resolve_from_root(monkeypatch):
    monkeypatch.setenv("RAG_INDEX_DIR", "my-index")
    assert Config().index_dir == ROOT / "my-index"


# ---------- Streamlit UI ----------
def test_streamlit_app(ollama, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("OLLAMA_URL", ollama)
    monkeypatch.setenv("RAG_EMBED_MODEL", "fake-embed")
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "idx"))
    monkeypatch.setenv("RAG_RESULTS_DIR", str(tmp_path / "res"))

    (tmp_path / "res").mkdir()
    row = {"id": "q01", "type": "single", "question": "Q", "answer": "A", "reference": "A", "correct": False,
           "hit": 1.0, "rr": 1.0, "retrieved": ["d"], "gold": ["d"], "judge_reason": "r"}
    (tmp_path / "res" / "baseline.json").write_text(json.dumps(
        {"name": "baseline", "timestamp": "t", "config": {"chat_model": "m"}, "summary": {"accuracy": 0.0},
         "rows": [row]}), encoding="utf-8")

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert any("尚未建立索引" in w.value for w in at.sidebar.warning)

    at.sidebar.button[0].click().run()  # 重建索引
    assert not at.exception
    assert at.sidebar.selectbox[0].value == "fake-chat:latest"

    # 打字提問：串流回答 + 來源
    at.chat_input[0].set_value("VPN 錯誤代碼 E-1042 怎麼處理？").run()
    assert not at.exception
    msgs = at.session_state.messages
    assert msgs[-1]["role"] == "assistant" and msgs[-1]["content"]
    assert any(h["chunk_id"].startswith("it-vpn-guide") for h in msgs[-1]["hits"])
    assert "首字" in msgs[-1]["meta"]

    # 清除對話後，點範例問題也能提問
    at.sidebar.button[1].click().run()
    assert at.session_state.messages == []
    at.button(key="ex0").click().run()
    assert not at.exception
    assert at.session_state.messages[0]["content"] == "現在每週最多可以遠端工作幾天？"
    assert at.session_state.messages[1]["role"] == "assistant"

    # 評估頁
    at.sidebar.radio[0].set_value("📊 評估結果").run()
    assert not at.exception
    assert len(at.metric) == 6 and len(at.dataframe) == 1
    assert any("q01" in e.label for e in at.expander)

    # 文件庫
    at.sidebar.radio[0].set_value("📚 文件庫").run()
    assert not at.exception
    assert len(at.code) >= 1  # Chunk 分頁


# ---------- 2.2 已廢止文件 ----------
def test_vector_store_prefilter():
    import numpy as np
    from rag.chunker import Chunk
    from rag.vector_store import VectorStore
    chunks = [Chunk("a#0", "a", "舊", {"status": "deprecated"}),
              Chunk("b#0", "b", "新", {"status": "active"}),
              Chunk("c#0", "c", "其他", {})]
    vecs = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    store = VectorStore(chunks, vecs)
    assert store.search([1, 0], 2)[0][0].doc_id == "a"
    from rag.pipeline import is_active
    got = [c.doc_id for c, _ in store.search([1, 0], 2, where=is_active)]
    assert got == ["b", "c"]  # 前過濾：仍拿滿 k 筆
    assert store.search([1, 0], 5, where=lambda c: False) == []


def test_build_prompt_annotate():
    from rag.chunker import Chunk
    from rag.pipeline import build_prompt
    hits = [(Chunk("x#0", "x", "內容", {"status": "deprecated", "effective_date": "2023-01-01"}), 0.9)]
    plain = build_prompt("問", hits)
    ann = build_prompt("問", hits, "annotate")
    assert "已廢止" not in plain[1]["content"] and "現行" not in plain[0]["content"]
    assert "【狀態: 已廢止】【生效日: 2023-01-01】" in ann[1]["content"]
    assert "現行" in ann[0]["content"]


def test_deprecated_docs_never_gold():
    """評估集沒有任何題目以已廢止文件為正確來源，所以 exclude 不會誤刪答案。"""
    import json
    from rag.config import ROOT
    from rag.loader import load_documents
    dep = {d.doc_id for d in load_documents(ROOT / "data" / "docs") if d.metadata.get("status") == "deprecated"}
    assert len(dep) == 8
    for line in open(ROOT / "data" / "eval" / "qa_v2.jsonl", encoding="utf-8"):
        assert not set(json.loads(line)["sources"]) & dep


def test_select_items_tags_and_ids():
    from argparse import Namespace
    from rag.config import ROOT
    from rag.evaluation import load_qa
    from scripts.evaluate import select_items
    items = load_qa(ROOT / "data" / "eval" / "qa_v2.jsonl")
    v = select_items(items, Namespace(tags="version", ids=None, limit=None))
    assert v and all("version" in q.tags for q in v)
    assert len(select_items(items, Namespace(tags="multi", ids=None, limit=None))) == 44
    assert [q.id for q in select_items(items, Namespace(tags=None, ids="q01,q17", limit=None))] == ["q01", "q17"]


# ---------- 2.3 多跳檢索 ----------
def test_parse_subqueries():
    from rag.pipeline import parse_subqueries
    q = "資深工程師國內出差住宿上限？"
    assert parse_subqueries('好的：["資深工程師是什麼職級", "住宿上限"]', q) == [q, "資深工程師是什麼職級", "住宿上限"]
    assert parse_subqueries("看不懂", q) == [q]                       # 解析失敗退回原問題
    assert parse_subqueries(f'["{q}"]', q) == [q]                     # 單跳不重複
    assert len(parse_subqueries('["a","b","c","d","e"]', q)) == 4     # 原問題 + 最多 3 個


def test_rrf_merge():
    from rag.chunker import Chunk
    from rag.pipeline import rrf_merge
    a, b, c, d = (Chunk(f"{x}#0", x, x) for x in "abcd")
    merged = rrf_merge([[(a, .9), (b, .8)], [(c, .7), (a, .6)], [(d, .5)]], k=3)
    ids = [ch.doc_id for ch, _ in merged]
    assert ids[0] == "a"                     # 在兩份清單都出現 → 分數最高
    assert len(ids) == 3 and len(set(ids)) == 3
    assert merged[0][1] == .9                # 顯示的分數保留最高相似度


def test_evaluate_multi_hop(tmp_path, monkeypatch):
    import json
    import subprocess
    import sys
    from tests import fake_ollama
    from rag.config import ROOT
    server, url = fake_ollama.start()
    env = {**__import__("os").environ, "OLLAMA_URL": url, "RAG_EMBED_MODEL": "fake-embed",
           "RAG_INDEX_DIR": str(tmp_path / "idx"), "RAG_RESULTS_DIR": str(tmp_path / "res")}
    subprocess.run([sys.executable, "-m", "scripts.build_index"], cwd=ROOT, env=env, check=True, capture_output=True)
    subprocess.run([sys.executable, "-m", "scripts.evaluate", "--model", "fake-chat", "--multi-hop", "decompose",
                    "--tags", "multi", "--limit", "3", "--name", "mh"], cwd=ROOT, env=env, check=True, capture_output=True)
    out = json.loads((tmp_path / "res" / "mh.json").read_text(encoding="utf-8"))
    assert out["config"]["multi_hop"] == "decompose"
    assert all(len(r["queries"]) == 3 for r in out["rows"])
    assert all(len(r["retrieved_chunks"]) <= 5 for r in out["rows"])
    server.shutdown()
