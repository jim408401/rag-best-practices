# RAG 最佳實務：從 Naive RAG 到企業級 Agentic RAG

一個**漸進式演進**的 RAG 專案：先手刻最小可運作的 naive RAG 當作基準線，再一次只加入一個策略並量測效果，最後走到具備權限控管、可觀測、可上線的企業級系統與 Agentic RAG。

- 不使用 LangChain / LlamaIndex，核心邏輯全部手刻（約 400 行 Python），每一層都看得懂。
- LLM 與 embedding 皆使用本地端 [Ollama](https://ollama.com)，可自由選擇模型，資料不出本機。
- 內建中文虛構企業知識庫（26 份文件）與 52 題評估集，所有改進都用數字說話。

## 快速開始

需要先安裝 [uv](https://docs.astral.sh/uv/)（macOS：`brew install uv` 或 `curl -LsSf https://astral.sh/uv/install.sh | sh`）。uv 會自動下載對應的 Python 版本並建立 `.venv`，不需要自己建虛擬環境。

```bash
uv sync                                                # 安裝 Python 與所有套件（含 pytest）
cp .env.example .env                                   # 環境變數設定檔，依需要修改
ollama pull bge-m3                                     # embedding
ollama pull gemma4:e4b                                 # 對話模型，可換成任何已安裝的模型

uv run python -m scripts.build_index                   # 建索引
uv run streamlit run app.py                            # 網頁介面（http://localhost:8501）
uv run python -m scripts.ask --sources                 # 或用 CLI 互動問答
uv run python -m scripts.evaluate --model gemma4:e4b   # 跑評估，結果存到 results/
uv run pytest                                          # 測試（使用假 Ollama，不需下載模型）
```

## 網頁介面

`uv run streamlit run app.py` 開啟後有兩個分頁：

- **💬 問答**：側邊欄可從本機 Ollama 模型清單中選擇對話模型、調整 Top-k 與 Temperature、一鍵重建索引。每則回答都能展開看到檢索到的片段、相似度分數與延遲。
- **📊 評估結果**：讀取 `results/*.json`，並排比較各次實驗的指標，也可以逐題篩選答錯的題目，看是檢索失敗還是生成失敗。

## 環境變數

所有設定都可以寫在 `.env`（範本：[`.env.example`](.env.example)，`.env` 不會進版控）。優先順序：CLI 參數或 UI 選擇 > 終端機環境變數 > `.env` > 程式預設值。

| 變數 | 預設值 | 說明 |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama 服務位址 |
| `RAG_EMBED_MODEL` | `bge-m3` | Embedding 模型，換了要重建索引 |
| `RAG_CHAT_MODEL` | `gemma4:e4b` | 預設對話模型 |
| `RAG_TEMPERATURE` | `0` | 生成溫度 |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `300` / `50` | 切塊字數與重疊 |
| `RAG_TOP_K` | `3` | 檢索片段數 |
| `RAG_DOCS_DIR` / `RAG_INDEX_DIR` / `RAG_EVAL_FILE` / `RAG_RESULTS_DIR` | 見 `.env.example` | 路徑，相對路徑以專案根目錄為準 |

## 專案結構

```
pyproject.toml      專案與相依套件（uv 管理，鎖定版本在 uv.lock）
app.py              Streamlit 網頁介面
.env.example        環境變數範本
rag/
  config.py         所有可調參數與 .env 載入
  loader.py         讀 Markdown 與 front matter
  chunker.py        切塊：fixed（固定字數）/ markdown（結構化）
  llm.py            Ollama HTTP client（embed / chat / list models）
  vector_store.py   numpy 暴力餘弦相似度檢索
  pipeline.py       檢索 → prompt → 生成
  evaluation.py     Hit@k / Recall@k / MRR / LLM-as-a-judge
scripts/            build_index、ask、evaluate 三個 CLI
data/docs/          星澄科技（虛構）內部文件
data/eval/qa.jsonl  評估集：單跳 34、多跳 10、無答案 8
docs/               每一步的原理說明
results/            每次實驗的完整結果（JSON）
```

## 實驗紀錄

固定條件：評估集 `qa.jsonl`（52 題）、embedding `bge-m3`、對話與評審模型 `gemma4:e4b`、MacBook Air 本機執行。

| 實驗 | 改變了什麼 | 評審 | Hit@3 | Recall@3 | MRR | Accuracy | 多跳 Accuracy | 拒答正確率 | 平均延遲(s) |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 固定 300 字切塊 / overlap 50 / top-3 向量檢索 | v1 | 1.000 | 0.939 | 0.989 | 0.712 | 0.400 | 1.000 | 50.2* |
| baseline | （同上，只換評審重新評分） | v2 | 1.000 | 0.939 | 0.989 | 0.846 | 0.400 | 1.000 | 50.2* |
| markdown-chunking | 結構化切塊：依標題切、表格不拆、加上下文標頭（[說明](docs/02-structured-chunking.md)） | v2 | 待跑 | | | | | | |

\* v1 的延遲包含評審呼叫的時間，之後的實驗只計 RAG 本身（檢索加生成）。

**Baseline 觀察**（詳見 [錯誤分析](docs/01-naive-rag.md#9-baseline-結果分析)）：15 題判錯中，大多是評審太嚴格，真正答錯的 6 題全部是多跳題（其中 q42 是表格被切斷）。改用 v2 評審後正確率為 0.846，剩下的錯誤集中在多跳題，所以接著針對切塊與多跳檢索改進。

## 文件

- [路線圖](docs/00-roadmap.md)
- [第 1 步：Naive RAG 基準線](docs/01-naive-rag.md)
- [第 2.1 步：結構化切塊](docs/02-structured-chunking.md)

> 資料集中的公司、人名、Email 與數字皆為虛構。
