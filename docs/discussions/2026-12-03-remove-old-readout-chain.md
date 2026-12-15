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

原型和維護中的實驗列在同一份清單，GUI、MCP 和文件都沒有區分哪些方法已按量測需求驗過。[K-cycle 只留主擬合](2026-11-22-chain-joint-fit-only.md)當時只刪附加的診斷擬合，仍假定主擬合有用。這次使用者重新問的是整套實驗是否符合需求。

只刪 chain T1，還會留下共用同一套擬合的其他四種循環式實驗；刪掉整個循環式讀出鏈，讀出鏈掃頻與讀出調參兩族原型仍在。使用者選擇全刪，並表示這些實驗完全沒用過，不必相容。

## 留下的工作

當時另規劃不打驅動脈衝的 T1／溫度讀出鏈和通用讀出調參，沒有重做循環式 Rabi 與 T2。這次刪的是軟體入口，不是[舊 single-shot 資料對讀出鏈可辨識性的研究](2026-12-01-readout-chain-identifiability-singleshot-check.md)；該研究仍記錄新方法要面對的布居可辨識性限制。

## 依據

原始問答未入庫。若要核對刪除範圍、離線讀舊存檔或重查舊比較，可從最後仍有原型的 `f38c8a925` 建立獨立 worktree。
