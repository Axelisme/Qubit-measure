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

使用者選擇移除三族原型：循環式讀出鏈的 amp Rabi、len Rabi、T1、T2 echo 和 T2 Ramsey，two-tone 讀出鏈掃頻，以及用熱鏈或 Rπ 評分的讀出調參。GUI 少了 12 個實驗入口，MCP 少了 9 個 recipe。未加相容層，GUI 不能開啟或重新分析這些實驗的舊存檔。

## 問題

原型和維護中的實驗列在同一份清單。從 GUI、MCP 或實驗文件無法分辨哪些方法已檢查過是否符合量測需求。使用者說：「舊讀書鏈實作屬於是把prototype混合進業務邏輯的糟糕實踐，完全沒打磨過也沒檢查是否符合需求，我建議刪掉重做」。

## 考慮過的選項

可只刪循環式讀出鏈、刪除三族，或只刪要重做的 chain T1。先前的 [K-cycle 只留主擬合](2026-11-22-chain-joint-fit-only.md) 刪的是多餘的診斷擬合，仍假定主擬合有用途。這次問的是整套方法是否符合需求。使用者選擇三族全刪，並說「不用兼容，完全沒用過」。

## 未採用的選項

- 只刪循環式讀出鏈：讀出鏈掃頻與讀出調參同樣是未打磨的原型，仍會留在可用實驗清單。
- 只刪 chain T1：其餘四個循環式實驗共用同一套擬合，仍會留下被質疑的方法。

## 留下的問題

不用驅動脈衝的 T1／溫度讀出鏈和通用讀出調參另行實作。循環式 Rabi 與 T2 不重做。若要離線讀取舊存檔或重查舊比較，可用 `git worktree add --detach <path> f38c8a925` 取回刪除前的程式碼。

## 依據

刪除範圍及不相容的裁決出自 2026-12-03 的討論。原始問答未入庫，使用者的判斷摘錄如上。`f38c8a925` 是被刪實驗最後存在的 commit。[讀出鏈可辨識性研究](2026-12-01-readout-chain-identifiability-singleshot-check.md) 保留新方法要處理的布居可辨識性限制。
