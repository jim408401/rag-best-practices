"""Streamlit 網頁介面：問答、模型切換、檢索來源檢視、評估結果瀏覽。

啟動：
    uv run streamlit run app.py

UI 只負責「呈現」，所有 RAG 邏輯都呼叫 rag/ 套件，和 CLI 共用同一套程式碼，
所以 UI 上看到的結果和 `scripts.evaluate` 量到的分數是一致的。
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from rag.config import Config
from rag.llm import OllamaClient, OllamaError
from rag.pipeline import NaiveRAG, build_index
from rag.vector_store import VectorStore

st.set_page_config(page_title="星澄科技知識助理 · RAG", page_icon="🔎", layout="wide")


# ---------------- 資源載入（快取） ----------------
@st.cache_resource(show_spinner=False)
def load_store(index_dir: str, mtime: float) -> VectorStore:
    # mtime 只用來讓快取在重建索引後失效
    return VectorStore.load(index_dir)


def index_mtime(cfg: Config) -> float:
    f = cfg.index_dir / "vectors.npy"
    return f.stat().st_mtime if f.exists() else 0.0


@st.cache_data(ttl=30, show_spinner=False)
def list_models(url: str) -> list[str]:
    return OllamaClient(url).list_models()


cfg = Config()
client = OllamaClient(cfg.ollama_url)

# ---------------- 側邊欄：設定 ----------------
with st.sidebar:
    st.header("⚙️ 設定")

    try:
        all_models = list_models(cfg.ollama_url)
        st.success(f"已連線 Ollama：{cfg.ollama_url}")
    except Exception as e:  # noqa: BLE001
        all_models = []
        st.error(f"連不到 Ollama（{cfg.ollama_url}）\n\n請先執行 `ollama serve`。\n\n{e}")

    embed_prefix = cfg.embed_model.split(":")[0]
    chat_models = [m for m in all_models if not m.startswith(embed_prefix)] or [cfg.chat_model]
    default_idx = next((i for i, m in enumerate(chat_models) if m.startswith(cfg.chat_model)), 0)
    chat_model = st.selectbox("對話模型", chat_models, index=default_idx,
                              help="清單來自本機 `ollama list`；預設值可在 .env 的 RAG_CHAT_MODEL 設定")
    top_k = st.slider("Top-k（檢索片段數）", 1, 10, cfg.top_k)
    temperature = st.slider("Temperature", 0.0, 1.0, float(cfg.temperature), 0.1,
                            help="0 = 每次回答一致（評估用）；越高越有變化")
    show_sources = st.toggle("顯示檢索來源", value=True)

    st.divider()
    st.subheader("📚 索引")
    store = None
    if index_mtime(cfg):
        store = load_store(str(cfg.index_dir), index_mtime(cfg))
        m = store.meta
        st.caption(f"{m.get('num_docs')} 份文件 · {m.get('num_chunks')} 個 chunk\n\n"
                   f"embedding：`{m.get('embed_model')}`\n\n"
                   f"切塊：{m.get('chunker', 'fixed')}，{m.get('chunk_size')} 字 / overlap {m.get('chunk_overlap')}")
    else:
        st.warning("尚未建立索引")

    if st.button("🔄 重建索引", width="stretch", disabled=not all_models):
        with st.spinner(f"使用 {cfg.embed_model} 建立索引中…"):
            try:
                new_store = build_index(cfg, client)
                new_store.save(cfg.index_dir)
                st.cache_resource.clear()
                st.rerun()
            except OllamaError as e:
                st.error(str(e))

    if st.button("🗑️ 清除對話", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# ---------------- 主畫面 ----------------
st.title("🔎 星澄科技知識助理")
st.caption("Naive RAG baseline · 本地 Ollama · 資料皆為虛構")

tab_chat, tab_eval = st.tabs(["💬 問答", "📊 評估結果"])


def render_sources(hits: list[dict]) -> None:
    with st.expander(f"檢索來源（{len(hits)} 筆）"):
        for h in hits:
            st.markdown(f"**{h['title']}** · `{h['chunk_id']}` · 相似度 **{h['score']:.3f}**")
            st.text(h["text"])


with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if not st.session_state.messages:
        st.info("試試看：「現在每週最多可以遠端工作幾天？」「資深工程師國內出差住宿上限多少？」「VPN 出現 E-1042 怎麼辦？」")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("hits") and show_sources:
                render_sources(msg["hits"])
            if msg.get("meta"):
                st.caption(msg["meta"])

    question = st.chat_input("輸入問題…", disabled=store is None or not all_models)
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            run_cfg = Config(chat_model=chat_model, top_k=top_k, temperature=temperature,
                             embed_model=store.meta.get("embed_model", cfg.embed_model))
            try:
                with st.spinner("檢索與生成中…"):
                    result = NaiveRAG(run_cfg, client, store).ask(question)
                hits = [{"chunk_id": c.chunk_id, "title": c.metadata.get("title", c.doc_id),
                         "score": s, "text": c.text} for c, s in result.hits]
                t = result.timings
                meta = f"{chat_model} · 檢索 {t['retrieve_s'] * 1000:.0f} ms · 生成 {t['generate_s']:.1f} s"
                st.markdown(result.answer)
                if show_sources:
                    render_sources(hits)
                st.caption(meta)
                st.session_state.messages.append(
                    {"role": "assistant", "content": result.answer, "hits": hits, "meta": meta})
            except (OllamaError, ValueError) as e:
                st.error(str(e))

with tab_eval:
    files = sorted(cfg.results_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        st.info("還沒有評估結果。執行 `uv run python -m scripts.evaluate --model <模型> --name baseline` 後會出現在這裡。")
    else:
        runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        st.subheader("實驗比較")
        summary = pd.DataFrame([{"實驗": r["name"], "時間": r["timestamp"],
                                 "模型": r["config"].get("chat_model"), **r["summary"]} for r in runs])
        st.dataframe(summary, hide_index=True, width="stretch")

        st.subheader("逐題檢視")
        chosen = st.selectbox("選擇實驗", [r["name"] for r in runs])
        run = next(r for r in runs if r["name"] == chosen)
        rows = pd.DataFrame(run["rows"])
        types = st.multiselect("題型", ["single", "multi", "unanswerable"],
                               default=["single", "multi", "unanswerable"])
        only_wrong = st.checkbox("只看答錯的題目")
        view = rows[rows["type"].isin(types)]
        if only_wrong:
            view = view[~view["correct"]]
        st.dataframe(
            view[["id", "type", "question", "answer", "reference", "correct", "hit", "rr", "retrieved", "gold",
                  "judge_reason"]],
            hide_index=True, width="stretch",
        )
