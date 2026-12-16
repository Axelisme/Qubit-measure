---
date: 2026-11-23
status: superseded
superseded_by: 2026-11-24-cz-optimize-native-labber-format.md
related:
  - 2026-11-23-labber-scalar-index-axis.md
basis:
  repo: 37c2bbac59a004668e08a50df906daed5d49994d
  external: null
---

# CZ 最佳化的 Labber 選集

## 結論

使用者 2026-11-23 確認完整 RunResult 要能從 Native 還原，採 Native 保存所有 Result 變數，包括分類計數 `sums` 和 CZ 起點時長 `duration`。使用者也確認 Labber 只匯出 `params` 和 `peak`，各用一個 log 並保留原軸。當時由 `CZOptimizeExp.AXES_SPEC` 宣告獨立網格與選集。Writer 恢復拒絕無軸變數，不改 reader。逐欄單位的需求隨後使 [具名 Native 與 Labber 欄位](2026-11-24-cz-optimize-native-labber-format.md)取代這套矩陣格式。

## 為什麼不從 cfg 取時長

Run 讀波形時才知道起點時長。Native cfg 對起點 arb 只留資產路徑與身分，同路徑換檔可能得到不同時長，原檔刪掉則讀不到。當時以合成檔核對過兩種情況。使用者起初選從 cfg 找時長，實作前查證才發現前提不成立：從 cfg 指到的現存資產取時長不是還原 Run。補進 arb cfg 又會改所有 arb 的 cfg 格式。

只替 scalar 加[索引軸](2026-11-23-labber-scalar-index-axis.md)也不夠，因為分類計數、參數和峰值仍不共用網格。既有 Labber 選集可保留所需參數與峰值，不用新增略過整份 Labber 的機制，也不必接受 Save All 長期部分失敗。Native 正本和衍生輸出見 [ADR-0063〈保存目的與 owner〉](../adr/0063-persistence-ownership.md#保存目的與-owner)，選集規則見[〈歷史 Load 與 cfg 版本〉](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)。

## 當時留下的問題

當時未改 Native 格式；等有專供 Run 固定值的 metadata 欄位，再評估是否搬移時長。查核紀錄未入庫。
