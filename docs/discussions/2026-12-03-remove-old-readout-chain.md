---
date: 2026-12-03
status: active
superseded_by: null
related:
  - docs/discussions/2026-11-22-chain-joint-fit-only.md
  - docs/discussions/2026-12-01-readout-chain-identifiability-singleshot-check.md
  - docs/adr/0072-module-boundaries.md
basis:
  - "repo@f38c8a925，舊讀出鏈實驗最後存在的 commit"
  - "2026-12-03 的刪除範圍與相容性裁決；原始問答未入庫"
---

# 刪除舊讀出鏈原型

## 結論

2026-12-03，使用者裁定移除三族未打磨的原型，不留相容層。刪除範圍是循環式讀出鏈的 amp Rabi、len Rabi、T1、T2 echo、T2 Ramsey，two-tone 讀出鏈掃頻，以及以熱鏈或 Rπ 評分的讀出調參。GUI 少了 12 個實驗入口，MCP 少了 9 個 recipe。這些實驗的舊存檔不能再從 GUI 開啟或重新分析。

## 為什麼刪三族

使用者指出，舊實作把未打磨、未檢查是否符合需求的原型混進了實驗的業務邏輯。GUI、MCP 和文件也把這些原型列在維護中的實驗旁邊，沒有區分。[K-cycle 只留主擬合](2026-11-22-chain-joint-fit-only.md)當時只刪附加的診斷擬合，仍假定主擬合有用。這次使用者重新問的是整套實驗是否符合需求。

只刪 chain T1，還會留下共用同一套擬合的其他四種循環式實驗；刪掉整個循環式讀出鏈，讀出鏈掃頻與讀出調參兩族原型仍在。使用者選擇全刪，不做相容層，理由是「不用兼容，完全沒用過」。本文沒有記「沒用過」的範圍；先前的主擬合比較確實用過保存的 amp Rabi 掃描。

## 留下的工作

當時決定另行實作一個不打驅動脈衝、同時估 T1 與溫度的讀出鏈實驗，並重做通用讀出調參。不重做循環式 Rabi 與 T2。這次移除的是原型實作以及軟體入口，不是[舊 single-shot 資料對讀出鏈可辨識性的研究](2026-12-01-readout-chain-identifiability-singleshot-check.md)；該研究仍記錄新方法要面對的布居可辨識性限制。

## 依據

原始問答未入庫。刪除的 GUI 與 MCP 入口可從 `9df52f164` 的差異核對；要離線讀舊存檔或重查舊比較，可用 `git worktree add --detach <path> f38c8a925` 取回原型最後存在的程式碼。
