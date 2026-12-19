---
title: Nebula API v2 開發者指南
department: 產品處
access: public
version: 2.3
effective_date: 2025-09-15
status: active
---
# Nebula API v2 開發者指南

## 認證

所有請求須在 HTTP header 帶上 `X-Nebula-Key: <API 金鑰>`。API 金鑰由管理員於「設定 → API」產生，每把金鑰有效期 1 年。

## 速率限制

超過方案的每分鐘呼叫上限時，API 回傳 HTTP 429，並在 `Retry-After` header 告知需等待的秒數。各方案上限請見 FAQ。

## 錯誤代碼

| HTTP 狀態 | 意義 |
|---|---|
| 401 | API 金鑰無效或已過期 |
| 403 | 方案不支援此功能 |
| 429 | 超過速率限制 |

## 版本

API v1 將於 2025-12-31 停止服務，請盡快改用 v2。
