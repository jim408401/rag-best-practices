"""Streamlit 網頁介面：知識問答、評估結果、文件庫。

啟動：
    uv run streamlit run app.py

UI 只負責「呈現」，所有 RAG 邏輯都呼叫 rag/ 套件，和 CLI 共用同一套程式碼，
所以 UI 上看到的結果和 `scripts.evaluate` 量到的分數是一致的。
"""

from __future__ import annotations

import html
import json
import re
import time

import pandas as pd
import streamlit as st

from rag.config import Config
from rag.llm import OllamaClient, OllamaError
from rag.loader import load_documents
from rag.pipeline import MULTI_HOP_MODES, VERSION_FILTERS, NaiveRAG, build_index, build_prompt
from rag.vector_store import VectorStore

st.set_page_config(page_title="星澄知識助理", page_icon="✨", layout="wide", initial_sidebar_state="expanded")

PAGES = ["💬 知識問答", "📊 評估結果", "📚 文件庫"]
EXAMPLES = [
    "現在每週最多可以遠端工作幾天？",
    "資深工程師國內出差，每晚住宿上限多少？",
    "VPN 出現錯誤代碼 E-1042 該怎麼辦？",
    "Nebula 哪個方案支援 SSO？SLA 是多少？",
]
ACCESS_LABEL = {"public": "公開", "internal": "內部", "confidential": "機密"}
TYPE_LABEL = {"single": "單跳", "multi": "多跳", "unanswerable": "無答案"}

CSS = """
<style>
#MainMenu, footer, .stAppDeployButton {display: none !important;}
.block-container {padding-top: 2rem; max-width: 1080px;}
section[data-testid="stSidebar"] {border-right: 1px solid #E5E7EB;}

/* 品牌 */
.brand {display:flex; align-items:center; gap:.65rem; margin:.2rem 0 1rem;}
.brand-logo {width:38px; height:38px; border-radius:10px; display:flex; align-items:center; justify-content:center;
  background:linear-gradient(135deg,#6366F1,#8B5CF6); color:#fff; font-size:1.2rem; font-weight:700;}
.brand-name {font-weight:700; font-size:1.05rem; line-height:1.2;}
.brand-sub {font-size:.75rem; color:#6B7280;}

/* 狀態膠囊與標籤 */
.pill {display:inline-flex; align-items:center; gap:.4rem; padding:.25rem .7rem; border-radius:999px;
  font-size:.78rem; font-weight:500;}
.pill.ok {background:#ECFDF5; color:#047857;} .pill.err {background:#FEF2F2; color:#B91C1C;}
.dot {width:7px; height:7px; border-radius:50%; background:currentColor;}
.badge {display:inline-block; padding:.1rem .5rem; border-radius:6px; font-size:.72rem; font-weight:500;
  background:#EEF2FF; color:#4338CA; margin:0 .3rem .3rem 0;}
.badge.gray {background:#F3F4F6; color:#4B5563;} .badge.red {background:#FEF2F2; color:#B91C1C;}
.badge.amber {background:#FFFBEB; color:#B45309;} .badge.green {background:#ECFDF5; color:#047857;}

/* 首頁 */
.hero {text-align:center; padding:3rem 1rem 1.5rem;}
.hero-logo {width:64px; height:64px; margin:0 auto 1rem; border-radius:18px; display:flex; align-items:center;
  justify-content:center; background:linear-gradient(135deg,#6366F1,#8B5CF6); color:#fff; font-size:2rem;
  box-shadow:0 10px 30px rgba(99,102,241,.25);}
.hero h1 {font-size:1.9rem; margin:0 0 .4rem; padding:0;}
.hero p {color:#6B7280; margin:0;}

/* 範例問題按鈕 */
.st-key-examples button {justify-content:flex-start; text-align:left; min-height:3.2rem; border-radius:12px;
  background:#FAFAFC; border:1px solid #E5E7EB;}
.st-key-examples button:hover {border-color:#6366F1; color:#4338CA;}

/* 對話 */
div[data-testid="stChatMessage"] {padding:.9rem 1rem; border-radius:14px;}
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {background:#F4F5FA;}
.cite {display:inline-block; padding:0 .45rem; margin:0 .1rem; border-radius:6px; font-size:.75rem;
  background:#EEF2FF; color:#4338CA; white-space:nowrap;}
.meta {font-size:.75rem; color:#9CA3AF; margin-top:.4rem;}

/* 來源卡片 */
.src {border:1px solid #E5E7EB; border-radius:12px; padding:.75rem .9rem; margin-bottom:.6rem; background:#fff;}
.src-head {display:flex; justify-content:space-between; align-items:center; gap:.5rem; margin-bottom:.35rem;}
.src-title {font-weight:600; font-size:.88rem;}
.src-crumb {font-size:.75rem; color:#6B7280; margin-bottom:.35rem;}
.src-score {font-size:.72rem; font-weight:600; color:#4338CA; white-space:nowrap;}
.bar {height:4px; background:#EEF2FF; border-radius:4px; margin-bottom:.5rem;}
.bar > span {display:block; height:100%; border-radius:4px; background:linear-gradient(90deg,#6366F1,#8B5CF6);}
.src-body {font-size:.8rem; color:#374151; line-height:1.55; max-height:11rem; overflow:auto;
  background:#FAFAFC; border-radius:8px; padding:.5rem .6rem; font-family:ui-monospace,Menlo,monospace;}

/* 文件庫 */
.st-key-doc h1 {font-size:1.5rem;} .st-key-doc h2 {font-size:1.2rem;} .st-key-doc h3 {font-size:1.05rem;}

/* 評估 */
.qa-row {font-size:.88rem; line-height:1.6;} .qa-label {color:#6B7280; font-size:.75rem; margin-top:.6rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ================================================================ 資源
@st.cache_resource(show_spinner=False)
def load_store(index_dir: str, mtime: float) -> VectorStore:
    return VectorStore.load(index_dir)  # mtime 只用來讓快取在重建索引後失效


@st.cache_data(ttl=30, show_spinner=False)
def list_models(url: str) -> list[str]:
    return OllamaClient(url).list_models()


@st.cache_data(show_spinner=False)
def load_docs(docs_dir: str) -> list[dict]:
    return [{"id": d.doc_id, "text": d.text, **d.metadata} for d in load_documents(docs_dir)]


def index_mtime(cfg: Config) -> float:
    f = cfg.index_dir / "vectors.npy"
    return f.stat().st_mtime if f.exists() else 0.0


cfg = Config()
client = OllamaClient(cfg.ollama_url)
docs = load_docs(str(cfg.docs_dir))
titles = {d["id"]: d.get("title", d["id"]) for d in docs}
st.session_state.setdefault("messages", [])


# ================================================================ 小工具
def esc(s) -> str:
    return html.escape(str(s))


def nl2br(s: str) -> str:
    """HTML 區塊裡不能有空行（否則 Markdown 會接手解析），所以先跳脫再把換行轉成 <br>。"""
    return esc(s).replace("\n", "<br>")


def prettify(answer: str) -> str:
    """把 [來源: doc-id] 換成好看的文件標籤。"""
    def repl(m: re.Match) -> str:
        ids = [x.strip() for x in re.split(r"[,，、]", m.group(1)) if x.strip()]
        return "".join(f'<span class="cite">📄 {esc(titles.get(i, i))}</span>' for i in ids)

    return re.sub(r"\[來源[:：]\s*([^\]]+)\]", repl, answer)


def split_header(chunk_text: str) -> tuple[str, str]:
    """markdown 切塊的第一行是「《標題》 章節」標頭；fixed 切塊沒有。"""
    first, _, rest = chunk_text.partition("\n")
    if first.startswith("《") and "》" in first:
        return first.split("》", 1)[1].strip(), rest
    return "", chunk_text


def source_cards(hits: list[dict]) -> str:
    cards = []
    for h in hits:
        crumb, body = split_header(h["text"])
        pct = max(0, min(100, int(h["score"] * 100)))
        badges = f'<span class="badge gray">{esc(h["department"])}</span>' if h.get("department") else ""
        if h.get("status") == "deprecated":
            badges += '<span class="badge red">已廢止</span>'
        cards.append(
            f'<div class="src"><div class="src-head"><div class="src-title">📄 {esc(h["title"])}</div>'
            f'<div class="src-score">相似度 {h["score"]:.3f}</div></div>'
            f'<div class="bar"><span style="width:{pct}%"></span></div>'
            f'<div class="src-crumb">{badges}{esc(crumb or h["chunk_id"])}</div>'
            f'<div class="src-body">{nl2br(body.strip())}</div></div>'
        )
    return "".join(cards)


def render_message(msg: dict, show_sources: bool) -> None:
    with st.chat_message(msg["role"], avatar=":material/person:" if msg["role"] == "user" else ":material/auto_awesome:"):
        if msg["role"] == "user":
            st.markdown(msg["content"])
            return
        st.markdown(prettify(msg["content"]), unsafe_allow_html=True)
        if msg.get("meta"):
            st.markdown(f'<div class="meta">{esc(msg["meta"])}</div>', unsafe_allow_html=True)
        if show_sources and msg.get("hits"):
            with st.expander(f"📎 參考來源（{len(msg['hits'])}）"):
                st.markdown(source_cards(msg["hits"]), unsafe_allow_html=True)


# ================================================================ 側邊欄
with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-logo">✦</div><div><div class="brand-name">星澄知識助理</div>'
        '<div class="brand-sub">RAG 最佳實務 · 本地 Ollama</div></div></div>',
        unsafe_allow_html=True,
    )
    page = st.radio("頁面", PAGES, label_visibility="collapsed")
    st.divider()

    try:
        all_models = list_models(cfg.ollama_url)
        st.markdown('<span class="pill ok"><span class="dot"></span>Ollama 已連線</span>', unsafe_allow_html=True)
    except Exception:  # noqa: BLE001
        all_models = []
        st.markdown('<span class="pill err"><span class="dot"></span>連不到 Ollama</span>', unsafe_allow_html=True)
        st.caption(f"請確認已執行 `ollama serve`（{cfg.ollama_url}）")

    embed_prefix = cfg.embed_model.split(":")[0]
    chat_models = [m for m in all_models if not m.startswith(embed_prefix)] or [cfg.chat_model]
    default_idx = next((i for i, m in enumerate(chat_models) if m.startswith(cfg.chat_model)), 0)

    with st.expander("⚙️ 模型與檢索", expanded=True):
        chat_model = st.selectbox("對話模型", chat_models, index=default_idx,
                                  help="清單來自本機 `ollama list`；預設值在 .env 的 RAG_CHAT_MODEL")
        top_k = st.slider("檢索片段數（Top-k）", 1, 10, cfg.top_k)
        temperature = st.slider("Temperature", 0.0, 1.0, float(cfg.temperature), 0.1,
                                help="0 = 每次回答一致（評估用）；越高越有變化")
        vf_labels = {"off": "不處理", "exclude": "檢索時排除", "annotate": "標示版本，以現行為準"}
        version_filter = st.selectbox(
            "已廢止文件", VERSION_FILTERS, index=VERSION_FILTERS.index(cfg.version_filter),
            format_func=vf_labels.get, help="第 2.2 步：預設值在 .env 的 RAG_VERSION_FILTER")
        mh_labels = {"off": "關閉", "decompose": "問題拆解（多跳）"}
        multi_hop = st.selectbox(
            "多跳檢索", MULTI_HOP_MODES, index=MULTI_HOP_MODES.index(cfg.multi_hop),
            format_func=mh_labels.get, help="第 2.3 步：先把問題拆成子問題再分別檢索；預設值在 .env 的 RAG_MULTI_HOP")
        show_sources = st.toggle("顯示參考來源", value=True)

    store = load_store(str(cfg.index_dir), index_mtime(cfg)) if index_mtime(cfg) else None
    with st.expander("🗂️ 索引", expanded=store is None):
        if store:
            m = store.meta
            st.markdown(
                f'<span class="badge">{esc(m.get("chunker", "fixed"))}</span>'
                f'<span class="badge gray">{m.get("num_docs")} 份文件</span>'
                f'<span class="badge gray">{m.get("num_chunks")} 個 chunk</span>',
                unsafe_allow_html=True,
            )
            st.caption(f"embedding：`{m.get('embed_model')}` · 上限 {m.get('chunk_size')} 字")
        else:
            st.warning("尚未建立索引")
        if st.button("🔄 重建索引", width="stretch", disabled=not all_models,
                     help=f"使用 .env 的設定（切塊：{cfg.chunker}）"):
            with st.spinner(f"使用 {cfg.embed_model} 建立索引中…"):
                try:
                    build_index(cfg, client).save(cfg.index_dir)
                    st.cache_resource.clear()
                    st.rerun()
                except OllamaError as e:
                    st.error(str(e))

    if page == PAGES[0]:
        if st.button("🗑️ 清除對話", width="stretch"):
            st.session_state.messages = []
            st.rerun()


# ================================================================ 頁面：知識問答
def answer(question: str) -> None:
    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        run_cfg = Config(chat_model=chat_model, top_k=top_k, temperature=temperature, version_filter=version_filter,
                         multi_hop=multi_hop, multi_hop_k=cfg.multi_hop_k,
                         embed_model=store.meta.get("embed_model", cfg.embed_model))
        try:
            with st.status("🔎 檢索相關文件…", expanded=False) as status:
                t0 = time.perf_counter()
                rag = NaiveRAG(run_cfg, client, store)
                hits = rag.retrieve(question)
                if len(rag.last_queries) > 1:
                    st.markdown("**拆解出的子問題**\n" + "\n".join(f"- {esc(q)}" for q in rag.last_queries[1:]))
                t_retrieve = time.perf_counter() - t0
                found = "、".join(dict.fromkeys(titles.get(c.doc_id, c.doc_id) for c, _ in hits))
                status.update(label=f"找到 {len(hits)} 段相關內容：{found}", state="complete")

            # 串流：一邊生成一邊顯示，第一個字出現的時間（time to first token）決定體感速度
            placeholder = st.empty()
            text, t_first = "", None
            t1 = time.perf_counter()
            for piece in client.chat_stream(chat_model, build_prompt(question, hits, version_filter), temperature):
                t_first = t_first or time.perf_counter() - t1
                text += piece
                placeholder.markdown(prettify(text) + " ▌", unsafe_allow_html=True)
            placeholder.markdown(prettify(text), unsafe_allow_html=True)
            t_total = time.perf_counter() - t1
        except (OllamaError, ValueError) as e:
            st.error(str(e))
            return

        hit_dicts = [{"chunk_id": c.chunk_id, "title": titles.get(c.doc_id, c.doc_id), "score": s, "text": c.text,
                      "department": c.metadata.get("department"), "status": c.metadata.get("status")}
                     for c, s in hits]
        meta = (f"{chat_model} · 檢索 {t_retrieve * 1000:.0f} ms · 首字 {t_first or 0:.1f} s · "
                f"生成 {t_total:.1f} s")
        st.markdown(f'<div class="meta">{esc(meta)}</div>', unsafe_allow_html=True)
        if show_sources:
            with st.expander(f"📎 參考來源（{len(hit_dicts)}）"):
                st.markdown(source_cards(hit_dicts), unsafe_allow_html=True)
    st.session_state.messages.append({"role": "assistant", "content": text, "hits": hit_dicts, "meta": meta})


def chat_page() -> None:
    ready = store is not None and bool(all_models)
    if not st.session_state.messages:
        st.markdown(
            '<div class="hero"><div class="hero-logo">✦</div><h1>有什麼想問的？</h1>'
            '<p>我會從星澄科技的內部文件中找答案，並標註出處。</p></div>',
            unsafe_allow_html=True,
        )
        if not ready:
            st.info("請先在左側確認 Ollama 已連線並建立索引。")
        with st.container(key="examples"):
            cols = st.columns(2)
            for i, q in enumerate(EXAMPLES):
                cols[i % 2].button(q, key=f"ex{i}", width="stretch", disabled=not ready,
                                   on_click=lambda q=q: st.session_state.update(pending=q))

    for msg in st.session_state.messages:
        render_message(msg, show_sources)

    # chat_input 放在最外層（不在 tab / column / container 裡），Streamlit 才會把它固定在畫面底部，
    # 新的對話也才會出現在輸入框上方。
    typed = st.chat_input("輸入問題，例如：特休怎麼算？", disabled=not ready)
    question = typed or st.session_state.pop("pending", None)
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        render_message(st.session_state.messages[-1], show_sources)
        answer(question)


# ================================================================ 頁面：評估結果
def eval_page() -> None:
    st.markdown("## 📊 評估結果")
    st.caption("每次執行 `scripts.evaluate` 都會在 results/ 產生一份結果。用同一份評估集比較，才知道策略有沒有用。")
    files = sorted(cfg.results_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        st.info("還沒有評估結果。執行 `uv run python -m scripts.evaluate --model <模型> --name baseline` 後會出現在這裡。")
        return
    all_runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]

    def eval_set(r: dict) -> str:
        return r["config"].get("eval_set") or "qa_v1"  # 舊結果沒有記錄評估集，一律視為 v1

    sets = list(dict.fromkeys(eval_set(r) for r in all_runs))
    chosen_set = st.radio("評估集", sets, horizontal=True,
                          help="不同評估集（不同考卷）的分數不能直接比較，所以分開顯示") if len(sets) > 1 else sets[0]
    runs = {r["name"]: r for r in all_runs if eval_set(r) == chosen_set}
    names = list(runs)

    c1, c2 = st.columns(2)
    chosen = c1.selectbox("實驗", names)
    others = [n for n in names if n != chosen]
    default_base = next((i for i, n in enumerate(others) if n.startswith("baseline")), 0)
    base = c2.selectbox("比較對象", others or ["（無）"], index=default_base if others else 0)
    run, ref = runs[chosen], runs.get(base)
    s, rs = run["summary"], (ref or {}).get("summary", {})

    def metric(col, label, key, pct=True, inverse=False):
        v, b = s.get(key), rs.get(key)
        delta = None if v is None or b is None else (v - b) * (100 if pct else 1)
        value = "–" if v is None else (f"{v * 100:.1f}%" if pct else f"{v:.1f} s")
        col.metric(label, value, None if delta is None else f"{delta:+.1f}" + (" pt" if pct else " s"),
                   delta_color="inverse" if inverse else "normal")

    cols = st.columns(6)
    metric(cols[0], "正確率", "accuracy")
    metric(cols[1], "多跳正確率", "accuracy_multi")
    metric(cols[2], "拒答正確率", "refusal_acc")
    if s.get("evidence_recall") is not None:
        metric(cols[3], "證據召回率", "evidence_recall")
        metric(cols[4], "Hit@1", "hit@1")
    else:
        metric(cols[3], "Recall@k", "recall@k")
        metric(cols[4], "MRR", "mrr")
    metric(cols[5], "平均延遲", "avg_latency_s", pct=False, inverse=True)
    ci = s.get("accuracy_ci95")
    if ci and s.get("accuracy") is not None:
        st.caption(f"正確率 95% 信賴區間：{ci[0] * 100:.1f}% – {ci[1] * 100:.1f}%（共 {s.get('n')} 題）。"
                   "兩個實驗差距小於這個範圍時，請用 `scripts.compare` 做 McNemar 檢定再下結論。")

    cfg_r = run.get("config", {})
    st.markdown(
        f'<span class="badge">{esc(cfg_r.get("chat_model", "?"))}</span>'
        f'<span class="badge gray">切塊 {esc(cfg_r.get("index", {}).get("chunker", "fixed"))}</span>'
        f'<span class="badge gray">top-k {esc(cfg_r.get("top_k", "?"))}</span>'
        f'<span class="badge gray">廢止文件 {esc(cfg_r.get("version_filter", "off"))}</span>'
        f'<span class="badge gray">多跳 {esc(cfg_r.get("multi_hop", "off"))}</span>'
        f'<span class="badge gray">評審 {esc(cfg_r.get("judge_model", "?"))} · {esc(cfg_r.get("judge_version", "v1"))}</span>'
        f'<span class="badge gray">{esc(run.get("timestamp", ""))}</span>',
        unsafe_allow_html=True,
    )

    st.markdown("#### 所有實驗")
    table = pd.DataFrame([{
        "實驗": n, "評審": r["config"].get("judge_version", "v1"),
        "切塊": r["config"].get("index", {}).get("chunker", "fixed"),
        "廢止文件": r["config"].get("version_filter", "off"),
        "多跳": r["config"].get("multi_hop", "off"),
        "正確率": r["summary"].get("accuracy"), "單跳": r["summary"].get("accuracy_single"),
        "多跳": r["summary"].get("accuracy_multi"), "Hit@1": r["summary"].get("hit@1"),
        "證據召回": r["summary"].get("evidence_recall"), "Recall@k": r["summary"].get("recall@k"),
        "MRR": r["summary"].get("mrr"),
    } for n, r in runs.items()])
    bar = lambda label: st.column_config.ProgressColumn(label, min_value=0, max_value=1, format="%.3f")  # noqa: E731
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={k: bar(k) for k in ["正確率", "單跳", "多跳", "Hit@1", "證據召回", "Recall@k", "MRR"]})

    st.markdown("#### 逐題檢視")
    f1, f2, f3 = st.columns([2, 1, 2], vertical_alignment="bottom")
    types = f1.multiselect("題型", list(TYPE_LABEL), default=list(TYPE_LABEL), format_func=TYPE_LABEL.get)
    only_wrong = f2.toggle("只看答錯", value=True)
    keyword = f3.text_input("搜尋題目", placeholder="關鍵字…")
    ref_rows = {r["id"]: r for r in (ref or {}).get("rows", [])}
    rows = [r for r in run["rows"] if r["type"] in types and (not only_wrong or not r["correct"])
            and keyword.lower() in r["question"].lower()]
    st.caption(f"共 {len(rows)} 題")
    for r in rows:
        before = ref_rows.get(r["id"], {}).get("correct")
        change = "" if before is None or before == r["correct"] else ("　🆙 由錯變對" if r["correct"] else "　🔻 由對變錯")
        with st.expander(f"{'✅' if r['correct'] else '❌'} {r['id']} · {TYPE_LABEL[r['type']]} · {r['question']}{change}"):
            gold = set(r["gold"])
            retrieved = "".join(
                f'<span class="badge {"green" if d in gold else "gray"}">{esc(titles.get(d, d))}</span>'
                for d in r["retrieved"])
            missing = "".join(f'<span class="badge red">缺：{esc(titles.get(d, d))}</span>'
                              for d in r["gold"] if d not in r["retrieved"])
            subs = r.get("queries", [])[1:]
            subs_html = (f'<div class="qa-label">子問題</div>' + "<br>".join(f"• {esc(q)}" for q in subs)) if subs else ""
            st.markdown(
                f'<div class="qa-row"><div class="qa-label">模型答案</div>{prettify(nl2br(r["answer"])) or "–"}'
                f'<div class="qa-label">標準答案</div>{nl2br(r["reference"])}'
                f'<div class="qa-label">評審理由</div>{esc(r["judge_reason"])}'
                f'<div class="qa-label">檢索到的文件（綠色 = 正確文件，紅色 = 沒撈到）</div>{retrieved}{missing}{subs_html}</div>',
                unsafe_allow_html=True,
            )


# ================================================================ 頁面：文件庫
def docs_page() -> None:
    st.markdown("## 📚 文件庫")
    st.caption("知識庫中的所有文件（星澄科技為虛構公司）。切到「Chunk」分頁可以看到這份文件在目前索引中被切成哪幾塊。")
    depts = sorted({d.get("department", "") for d in docs})
    c1, c2 = st.columns([1, 2])
    dept = c1.selectbox("部門", ["全部"] + depts)
    keyword = c2.text_input("搜尋文件", placeholder="標題或內容關鍵字…")
    shown = [d for d in docs if (dept == "全部" or d.get("department") == dept)
             and (keyword in d.get("title", "") or keyword in d["text"])]
    if not shown:
        st.info("沒有符合的文件。")
        return
    doc_id = st.selectbox(f"文件（{len(shown)} 份）", [d["id"] for d in shown], format_func=lambda i: titles.get(i, i))
    d = next(x for x in shown if x["id"] == doc_id)

    access = d.get("access", "")
    color = {"public": "green", "internal": "gray", "confidential": "amber"}.get(access, "gray")
    status_badge = ('<span class="badge red">已廢止</span>' if d.get("status") == "deprecated"
                    else '<span class="badge green">生效中</span>')
    st.markdown(
        f'<span class="badge gray">{esc(d.get("department", ""))}</span>'
        f'<span class="badge {color}">{esc(ACCESS_LABEL.get(access, access))}</span>{status_badge}'
        f'<span class="badge gray">版本 {esc(d.get("version", "–"))}</span>'
        f'<span class="badge gray">生效日 {esc(d.get("effective_date", "–"))}</span>',
        unsafe_allow_html=True,
    )
    tab_doc, tab_chunks = st.tabs(["內容", "Chunk"])
    with tab_doc:
        with st.container(border=True, key="doc"):
            st.markdown(d["text"])
    with tab_chunks:
        if not store:
            st.info("尚未建立索引。")
        else:
            chunks = [c for c in store.chunks if c.doc_id == doc_id]
            st.caption(f"切塊策略 `{store.meta.get('chunker', 'fixed')}`：這份文件被切成 {len(chunks)} 塊")
            for c in chunks:
                st.markdown(f"**`{c.chunk_id}`** · {len(c.text)} 字")
                st.code(c.text, language=None, wrap_lines=True)


{PAGES[0]: chat_page, PAGES[1]: eval_page, PAGES[2]: docs_page}[page]()
