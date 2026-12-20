# RAG 最佳實務：從 Naive RAG 到企業級 Agentic RAG

一個**漸進式演進**的 RAG 專案：先手刻最小可運作的 naive RAG 當作基準線，再一次只加入一個策略並量測效果，最後走到具備權限控管、可觀測、可上線的企業級系統與 Agentic RAG。

- 不使用 LangChain / LlamaIndex，核心邏輯全部手刻（約 400 行 Python），每一層都看得懂。
- LLM 與 embedding 皆使用本地端 [Ollama](https://ollama.com)，可自由選擇模型，資料不出本機。
- 內建中文虛構企業知識庫（86 份文件，含舊版規章、部門例外、會議紀錄等干擾）與 151 題評估集，所有改進都用數字與顯著性檢定說話。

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
uv run python -m scripts.compare results/A.json results/B.json   # 比較兩個實驗（McNemar 檢定）
uv run pytest                                          # 測試（使用假 Ollama，不需下載模型）
```

## 網頁介面

`uv run streamlit run app.py`（http://localhost:8501）。左側選單切換三個頁面：

- **💬 知識問答**：輸入框固定在底部，回答**串流**逐字顯示；先顯示檢索到哪些文件，再生成答案。答案中的 `[來源: …]` 會轉成文件標籤，展開「參考來源」可以看到每段 chunk 的相似度、部門與是否已廢止。每則回答都附上檢索時間、首字時間（time to first token）與生成時間。側邊欄可選模型、調整 Top-k 與 Temperature、重建索引。
- **📊 評估結果**：指標卡片會顯示和比較對象（預設為 baseline）的差異，並列出所有實驗的比較表。逐題檢視可篩選題型、只看答錯的題目，標出「由錯變對」與「由對變錯」，並用顏色標示每題撈到和缺少的正確文件。
- **📚 文件庫**：依部門瀏覽與搜尋文件，查看權限等級、版本、是否已廢止，以及這份文件在目前索引中被切成哪些 chunk，可以用來比較不同切塊策略的差異。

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
scripts/            build_index、ask、evaluate、compare 四個 CLI
data/docs/          星澄科技（虛構）內部文件，86 份
data/eval/qa_v2.jsonl  評估集 v2：151 題，含證據句與標籤；qa_v1.jsonl 為第一版 52 題
docs/               每一步的原理說明
results/            每次實驗的完整結果（JSON）
```

## 實驗紀錄

固定條件：embedding `bge-m3`、對話與評審模型 `gemma4:e4b`、MacBook Air 本機執行。**不同評估集的分數不能直接比較。**

### 評估集 v2（86 份文件、151 題）← 目前使用

| 實驗 | 改變了什麼 | Hit@1 | 證據完整率 | Accuracy（95% CI） | 多跳 | 拒答 | 延遲(s) |
|---|---|---|---|---|---|---|---|
| baseline | 固定 300 字切塊 / overlap 50 / top-3 向量檢索 | 0.857 | 0.767 | 0.854（0.789–0.902） | 0.682 | 0.944 | 21.6 |
| markdown-chunking | 結構化切塊（[說明](docs/02-structured-chunking.md)） | 0.842 | 0.820 | 0.848 | 0.659 | 1.000 | 16.2 |
| version-exclude | baseline + 檢索時排除已廢止文件（[說明](docs/04-version-filter.md)） | 0.910 | 0.789 | 0.868（0.804–0.913） | 0.705 | 0.944 | 20.2 |
| version-annotate | baseline + prompt 標示版本、以現行為準 | 選做 | | | | | |
| topk5（對照組） | exclude + top-k 改成 5，不拆解 | 待跑 | | | | | |
| multi-hop | exclude + 問題拆解 + RRF 合併、送 5 段（[說明](docs/05-multi-hop.md)） | 待跑 | | | | | |

**排除已廢止文件的結論**：Hit@1 0.857 → 0.910，證據完整率 3 題變好、0 題變差；正確率 7 題變好、5 題變差（p = 0.774，不顯著）。5 題退步中，q37 的答案與 baseline 幾乎一字不差卻被判錯（評審雜訊），q35、q118 兩次都沒撈到職級表（多跳問題），都不是排除舊版造成的。因為檢索指標全面改善、沒有任何證據退步，而且這是一條確定性的業務規則，**之後的實驗都以 exclude 為基礎疊加**。

**結構化切塊的結論**：檢索變好（證據完整率 +5.3 分，表格題、時間題提升最多），但 McNemar 檢定不顯著（p = 0.092）；正確率沒有變化（11 題變好、12 題變差，p = 1.0）。版本題證據完整率高達 0.909，正確率卻只有 0.636，代表瓶頸在模型把廢止版和現行版混在一起回答，所以下一步做「過濾已廢止文件」。預設切塊暫時維持 fixed。

為什麼要換評估集：v1 的檢索已經滿分、多跳題只有 10 題，量不出大多數策略的效果。詳見 [評估集 v2](docs/03-evaluation-v2.md)。

### 評估集 v1（26 份文件、52 題）— 已飽和，僅供參考

| 實驗 | 改變了什麼 | 評審 | Hit@3 | Recall@3 | MRR | Accuracy | 多跳 Accuracy | 拒答正確率 | 平均延遲(s) |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 固定 300 字切塊 / overlap 50 / top-3 向量檢索 | v1 | 1.000 | 0.939 | 0.989 | 0.712 | 0.400 | 1.000 | 50.2* |
| baseline | （同上，只換評審重新評分） | v2 | 1.000 | 0.939 | 0.989 | 0.846 | 0.400 | 1.000 | 50.2* |

\* v1 的延遲包含評審呼叫的時間，之後的實驗只計 RAG 本身（檢索加生成）。

**Baseline 觀察**（詳見 [錯誤分析](docs/01-naive-rag.md#9-baseline-結果分析)）：15 題判錯中，大多是評審太嚴格，真正答錯的 6 題全部是多跳題（其中 q42 是表格被切斷）。改用 v2 評審後正確率為 0.846，剩下的錯誤集中在多跳題，所以接著針對切塊與多跳檢索改進。

## 文件

- [路線圖](docs/00-roadmap.md)
- [第 1 步：Naive RAG 基準線](docs/01-naive-rag.md)
- [第 2.1 步：結構化切塊](docs/02-structured-chunking.md)
- [評估集 v2：先把量尺做好](docs/03-evaluation-v2.md)
- [第 2.2 步：處理已廢止文件](docs/04-version-filter.md)
- [第 2.3 步：多跳檢索](docs/05-multi-hop.md)

> 資料集中的公司、人名、Email 與數字皆為虛構。
