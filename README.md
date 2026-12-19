# RAG 最佳實務：從 Naive RAG 到企業級 Agentic RAG

一個**漸進式演進**的 RAG 專案：先手刻最小可運作的 naive RAG 當作基準線，再一次只加入一個策略並量測效果，最後走到具備權限控管、可觀測、可上線的企業級系統與 Agentic RAG。

- 不使用 LangChain / LlamaIndex，核心邏輯全部手刻（約 400 行 Python），每一層都看得懂。
- LLM 與 embedding 皆使用本地端 [Ollama](https://ollama.com)，可自由選擇模型，資料不出本機。
- 內建中文虛構企業知識庫（26 份文件）與 52 題評估集，所有改進都用數字說話。

## 快速開始

```bash
pip install -r requirements.txt
ollama pull bge-m3            # embedding
ollama pull qwen2.5:7b        # 對話模型，可換成任何已安裝的模型

python -m scripts.build_index                         # 建索引
python -m scripts.ask --sources                       # 互動問答（會列出本機模型讓你選）
python -m scripts.evaluate --model qwen2.5:7b         # 跑評估，結果存到 results/
pytest                                                # 單元測試（使用假 Ollama，不需下載模型）
```

可用環境變數覆寫預設值：`OLLAMA_URL`、`RAG_EMBED_MODEL`、`RAG_CHAT_MODEL`。

## 專案結構

```
rag/
  config.py         所有可調參數（實驗只改這裡）
  loader.py         讀 Markdown 與 front matter
  chunker.py        固定字數 + 重疊切塊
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

固定條件：評估集 `qa.jsonl`（52 題）、embedding `bge-m3`、評審模型固定。

| 實驗 | 改變了什麼 | Hit@k | Recall@k | MRR | Accuracy | 拒答正確率 | 平均延遲(s) |
|---|---|---|---|---|---|---|---|
| baseline | 固定 300 字切塊 / overlap 50 / top-3 向量檢索 | 待跑 | | | | | |

## 文件

- [路線圖](docs/00-roadmap.md)
- [第 1 步：Naive RAG 基準線](docs/01-naive-rag.md)

> 資料集中的公司、人名、Email 與數字皆為虛構。
