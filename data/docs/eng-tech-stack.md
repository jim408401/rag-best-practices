---
title: Nebula 技術架構概覽
department: 研發處
access: internal
version: 2025.3
effective_date: 2025-09-01
status: active
---
# Nebula 技術架構概覽

| 層級 | 技術 |
|---|---|
| 前端 | React + TypeScript |
| 後端 API | Go（核心服務）、Python（資料處理與 AI 功能） |
| 資料庫 | PostgreSQL（目前版本 13，升級計畫見研發處月會紀錄） |
| 快取 | Redis |
| 訊息佇列 | Kafka |
| 部署 | Kubernetes（台灣機房） |
| 監控 | Prometheus + Grafana |

新服務一律以 Go 或 Python 開發，使用其他語言須經技術委員會核准。
