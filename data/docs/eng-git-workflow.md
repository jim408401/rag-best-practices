---
title: Git 分支與提交規範
department: 研發處
access: internal
version: 2024.2
effective_date: 2024-06-01
status: active
---
# Git 分支與提交規範

- 預設分支為 `main`，受保護，禁止直接推送。
- 分支命名：`feature/JIRA-123-簡述`、`fix/JIRA-456-簡述`、`hotfix/簡述`。
- 提交訊息格式：`[JIRA-123] 動詞開頭的簡述`。
- 合併方式一律使用 squash merge。
- 合併後 7 天內刪除已合併的分支。
