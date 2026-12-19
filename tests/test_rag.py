import json
import subprocess
import sys

import numpy as np
import pytest

from rag.chunker import fixed_size_chunks
from rag.config import ROOT, Config
from rag.evaluation import is_refusal, load_qa, parse_judge, retrieval_metrics, summarize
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
    items = load_qa(ROOT / "data" / "eval" / "qa.jsonl")
    assert len({i.id for i in items}) == len(items)
    for item in items:
        assert item.type in {"single", "multi", "unanswerable"}
        assert all(s in docs for s in item.sources), item.id
        assert (item.type == "unanswerable") == (not item.sources)
        if item.type == "multi":
            assert len(item.sources) >= 2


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
    assert m == {"hit": 1.0, "recall": 0.5, "rr": 0.5}
    assert retrieval_metrics(["a"], ["z"])["rr"] == 0.0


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
