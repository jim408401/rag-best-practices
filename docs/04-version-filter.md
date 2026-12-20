# 第 2.2 步：處理已廢止文件（版本衝突）

> 一句話：企業知識庫裡永遠同時存在「新版」和「舊版」規章。模型撈到兩版之後會兩個都講，這一步要讓它只講現行版。

---

## 1. 為什麼做這個？

上一步（結構化切塊）的 v2 評估裡，**版本題**的數字很不正常：

| 標籤 | 證據完整率 | 正確率 |
|---|---|---|
| version（11 題） | 0.909 | 0.636 |

證據幾乎都撈到了，正確率卻很低。逐題看會發現同一個模式：

- **q01**「年資 3–5 年特休幾天？」：top-3 撈到 `hr-annual-leave-2023`（已廢止，12 天）和 `hr-annual-leave`（現行，14 天）。fixed 版直接回答 12 天；markdown 版回答「2023 版是 12 天、現行版是 14 天」。
- **q17**「出差回來多久要報帳？」：同時撈到 2022 版（60 天、紙本）和 2025 版，模型兩版都列。

**根因**：舊版和新版的內容幾乎一樣，只差幾個數字，所以向量相似度也幾乎一樣，舊版常常排在新版前面。對向量檢索來說，「已廢止」只是文件裡的兩個字，它不知道這兩個字代表「不要用」。

語料中有 8 份 `status: deprecated` 的文件，評估集中沒有任何題目以它們為正確來源（有測試保證），它們純粹是干擾。

## 2. 兩種解法：檢索端 vs 生成端

這一步刻意做成兩種模式，分別量測，因為它們代表兩種完全不同的設計思路：

| 模式 | 改哪裡 | 做法 | 優點 | 缺點 |
|---|---|---|---|---|
| `off` | — | baseline，不處理 | | |
| `exclude` | **檢索端** | 用文件的 front-matter `status` 做 metadata 過濾，已廢止的 chunk 根本不進候選 | 確定性的，100% 不會引用舊版；還多出一個名額給其他相關 chunk | 使用者真的想查舊制時查不到 |
| `annotate` | **生成端** | 照常檢索，但每段參考資料標上【狀態】【生效日】，system prompt 加一條「以現行、最新生效的版本為準」 | 保留查舊制的能力；不需要乾淨的 metadata 也能部分運作 | 靠模型遵守指令，小模型不一定聽話；舊版仍佔掉 top-k 名額 |

### 2.1 metadata 過濾：前過濾 vs 後過濾

`exclude` 用的是**前過濾**（pre-filter）：

```python
scores = vectors @ q
scores[~mask] = -inf      # 不合格的 chunk 直接出局
top_k(scores)             # 一定能拿滿 k 筆合格結果
```

另一種是**後過濾**（post-filter）：先取 top-k，再把不合格的丟掉。問題是如果 top-3 裡有 2 筆是舊版，最後只剩 1 筆，給模型的資料量變得不穩定。

這正是向量資料庫（Qdrant、pgvector、Milvus）花很多力氣解決的問題：在 HNSW 這類近似搜尋裡做前過濾很難，因為圖結構是不管 metadata 建的，過濾太嚴時圖會「斷掉」。我們用暴力搜尋，所以前過濾只是一個 mask，非常簡單。面試時被問到「向量資料庫的 metadata filtering 為什麼難」，可以從這裡講起。

### 2.2 為什麼 metadata 比 prompt 可靠

企業系統的原則：**能用確定性規則解決的，就不要交給 LLM。** 「已廢止的文件不能當答案」是一條明確的業務規則，用程式過濾是 100% 可靠的；放進 prompt 則是「拜託模型遵守」，對 4B 等級的小模型尤其不保險。

但 `exclude` 有一個前提：**metadata 必須是對的**。真實企業裡，文件常常沒有標 status，或舊版忘了標廢止。所以實務上兩者常一起用：有 metadata 的走過濾，沒有的靠 prompt 標示生效日讓模型判斷。

## 3. 實作

- `rag/vector_store.py`：`search(query_vector, k, where=None)`，`where` 是 `Chunk -> bool` 的過濾函式，用 mask 做前過濾。
- `rag/pipeline.py`：
  - `is_active(chunk)`：`status != "deprecated"`。
  - `NaiveRAG.retrieve()`：`version_filter == "exclude"` 時傳入 `where=is_active`。
  - `build_prompt(..., version_filter)`：`annotate` 時在每段參考資料前加 `【狀態: 現行/已廢止】【生效日: YYYY-MM-DD】`，並在 system prompt 加第 4 條規則。
- 設定：`.env` 的 `RAG_VERSION_FILTER`、評估的 `--version-filter`、網頁側邊欄「已廢止文件」選單。
- 切塊不用改，chunk 本來就帶著文件的 metadata，**不需要重建索引**。

## 4. 結果

執行方式（使用 fixed 切塊，只改這一個變因）：

```bash
uv run python -m scripts.build_index --chunker fixed
uv run python -m scripts.evaluate --model gemma4:e4b --version-filter exclude  --name version-exclude
uv run python -m scripts.evaluate --model gemma4:e4b --version-filter annotate --name version-annotate
uv run python -m scripts.compare results/baseline-v2.json results/version-exclude.json
uv run python -m scripts.compare results/baseline-v2.json results/version-annotate.json
```

> **想快一點**：加上 `--tags version` 只跑 11 題版本題（約 5 分鐘），`scripts.compare` 會自動只比較兩邊共同的題目。但完整的 151 題才能確認其他題型沒有退步。

> 開發時用假 embedding 做過只看檢索的對照（不代表真實分數）：`exclude` 讓 Hit@1 從 0.376 提高到 0.421、證據完整率從 0.361 提高到 0.384，方向符合預期。

### exclude 正式結果（gemma4:e4b，151 題，fixed 切塊）

| 指標 | baseline-v2 | version-exclude | 差異 |
|---|---|---|---|
| Hit@1 | 0.857 | 0.910 | +0.053 |
| MRR | 0.912 | 0.939 | +0.026 |
| 證據完整率 | 0.767 | 0.789 | +0.023 |
| 正確率 | 0.854 | 0.868 | +0.013 |
| 版本題正確率（11 題） | 0.636 | 0.727 | +0.091 |
| 平均延遲 | 21.6 s | 20.2 s | |

**McNemar 檢定**
- 證據完整率：3 題變好、0 題變差（p = 0.25）。
- 正確率：7 題變好、5 題變差（p = 0.774）。

**逐題看翻轉的 12 題**：全部都是 baseline 檢索結果裡含有已廢止文件的題目（共 40 題），代表過濾只影響它該影響的題目。

- 變好：q01、q02、q03 不再引用 2023 版特休辦法；q38、q120、q140 因為舊版讓出名額，第二份需要的文件被撈進來了（證據完整率 0 → 1）。
- 變差的 5 題都不是排除舊版的錯：
  - **q37**：兩次答案幾乎一字不差（只差一個句號），評審卻給了不同判決 → **評審雜訊**。
  - **q35、q118**：兩次都沒撈到「職級對照表」，模型不知道資深工程師是 L3、主任工程師是 L4；baseline 碰巧把所有職級都列出來而被判對 → **多跳檢索問題**，留給 2.3。
  - **q17**：空出的名額被「國外出差辦法」補上，模型多講了國外出差的規定 → 換掉一筆檢索結果的副作用。
  - **q18**：漏了「處長核准」→ 生成隨機遺漏。

**決定**：檢索指標全面改善、沒有任何證據退步，而且「已廢止的規定不能當答案」是確定性的業務規則，所以之後的實驗都以 exclude 為基礎疊加（`.env` 設 `RAG_VERSION_FILTER=exclude`）。annotate 列為選做。

## 5. 預期與觀察重點

- **exclude**：版本題正確率應該明顯上升（q01、q02、q03、q17）；因為多出名額，部分其他題的證據完整率也可能小幅上升。整體正確率的變化可能不顯著，因為版本題只有 11 題。這時要看 `by_tag` 的 version 列。
- **annotate**：預期版本題也會改善，但幅度小於 exclude。如果小模型還是兩版都列，就證明了「業務規則不要交給 prompt」。
- 兩者都要注意**拒答題**有沒有退步：annotate 加長了 prompt，可能影響模型行為。

## 6. 面試時可以怎麼講

> 「我發現版本題的證據召回率有 0.91，正確率卻只有 0.64，代表問題不在檢索而在新舊版本衝突。我做了兩種解法對照：一種是用 metadata 在檢索時前過濾已廢止文件，一種是在 prompt 標示生效日讓模型自己判斷。結果顯示〔填入〕。我的結論是明確的業務規則應該用確定性的 metadata 過濾，prompt 只當作 metadata 不完整時的備援。另外我用的是前過濾而不是後過濾，這樣不會因為過濾掉結果而讓 top-k 變少，這也是向量資料庫做 filtered search 時的核心難題。」
