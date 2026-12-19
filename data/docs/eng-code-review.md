---
title: 程式碼審查（Code Review）規範
department: 研發處
access: internal
version: 2025.1
effective_date: 2025-03-01
status: active
---
# 程式碼審查（Code Review）規範

## 核准門檻

- 一般 PR 至少需 1 位審查者核准（approve）才能合併。
- 涉及付款（payment）或權限（auth）模組的 PR，需 2 位審查者核准，其中至少 1 位職級為 L4 以上。
- 作者不得核准自己的 PR。

## PR 大小

單一 PR 變更建議不超過 400 行（不含自動產生檔案與測試資料）。超過者應拆分。

## 回應時效

審查者應於 1 個工作天（24 小時）內給予第一次回覆。

## 合併前檢查

CI 全數通過、無未解決的審查意見、PR 描述需包含測試方式。
