---
date: 2026-11-17
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
basis:
  repo: 89d125ae9f06063501a7e99f0b2566f0082f6aa8
  external: none
---

# 共用清單的 Pareto 選集與明確新增場景

## 結論

2026-11-17，Pareto 預設選集改由工具旁的名稱宣告決定，保留原 19 個場景，缺名便失敗。共用凍結清單可另放 profile 輸入，不會自動納入量表。新增場景須明示更新與單一新名稱；tests 側 reference producer 則先選列，再讀數值及求解。

## 為什麼分開存放與選取

若把清單全部列當成預設，加入 profile 後會從 19 列變 34 列，按當時宣告推算多約 270 次 policy dispatch，不是實測。每次 Pareto 執行還得先備好 profile reference，但去留判定不讀這些列。只取預設名稱與現有列的交集也沒採用，因為缺列是資料沒準備好，不應悄悄縮小量表。

另開 `tools/data/kernel_profile/` 會新增清單選取語意，改 `--index-dir` 與缺檔指令，使跨清單重名不受原全域檢查，也改變原本按 solver 分兩份的版面。若放任務目錄，任務收尾後指令會找不到清單，重測得再凍結。共用兩份既有清單和 cache 可以保留四欄身份、hash、格式和 reference key。顯式指定 index 仍全選，`scenario` 可單選非預設列。要新增 Pareto 場景，才同時改名稱宣告和清單列。

## 為什麼只明示新增一列

原 prepare 只認已在清單的名稱，新的已宣告 builder 無法發布第一列。按 inventory 自動同步又可能因一時缺宣告而刪列或換組。當時沿用 `update-index` 與 `scenario`，只接受兩份清單都沒有、且 builder 已宣告的一個名稱，附在指定 category 尾端，不動原位置。

原 reference producer 只有整批模式；單列模式先從清單選，再載入選中的數值。仍由 caller 指定各清單所用 solver，不讀 metadata 選 solver，不在失敗後換 solver，也不替未選列補建 payload。這沿用[凍結數值交接](2026-11-16-frozen-simulator-inputs.md)的資料與求解分工；[ADR-0072〈開發工具的數值交接〉](../adr/0072-module-boundaries.md)和 [ADR-0078〈凍結數值輸入與參考解交接〉](../adr/0078-evolution-module-boundary.md)將選取與計時、codec 分開。

本次在 `89d125ae9` 的基礎上只驗選取、發布、cache I/O。未重建真實 inventory、準備 reference 或跑 benchmark；冷重建及數值收益仍需各自授權與證據。現行清單格式見[場景資料說明](../../tools/data/family_pareto/README.md)，作者操作見[凍結數值場景用法](../../tools/README.md#freeze-numeric-scenes)。
