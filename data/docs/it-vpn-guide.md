---
title: VPN 連線使用說明與疑難排解
department: 資訊部
access: internal
version: 2025.3
effective_date: 2025-05-01
status: active
---
# VPN 連線使用說明與疑難排解

## 安裝

公司 VPN 使用 SecureLink 用戶端，請至 IT 自助入口下載。支援 Windows 10 以上與 macOS 13 以上；Linux 不在正式支援範圍。

連線伺服器位址：vpn.xingcheng.example，登入時使用公司帳號密碼並完成 MFA。

## 常見錯誤代碼

| 錯誤代碼 | 原因 | 處理方式 |
|---|---|---|
| E-1042 | 裝置憑證過期 | 至 IT 自助入口「憑證更新」重新下載憑證後重新啟動 SecureLink |
| E-2001 | MFA 驗證逾時 | 60 秒內於 Authenticator App 按下核准後重試 |
| E-3005 | 帳號已被鎖定 | 參照《帳號與密碼安全政策》申請解鎖 |
| E-4100 | 網路阻擋 UDP 443 | 切換至 TCP 模式（設定 → 進階 → 傳輸協定） |

若依上述方式仍無法連線，請向 IT 服務台開單，一般連線問題列為 P3。
