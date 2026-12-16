---
date: 2026-11-23
status: active
superseded_by: null
related:
  - 2026-11-24-swept-drive-cfg-minor.md
basis:
  repo:
    before_task: 2b8f628c31a181dfd9fe187859408c9f4d236c7e
---

# 表單先引用 library，試調再複製

## 結論

使用者 2026-11-23 要求查修無理由的複製。當時清查按作者宣告與 Run 行為分：若表單為了給 Run 使用而改 module 的值，才在 Open／Reset 複製成 inline；不是讓 Open／Reset 逐欄比較新舊數字。試調先用 Convert to inline。11-24 使用者確認兩個 CZ 校準入口都預設用 ref。現行複製分界見 [ADR-0073〈表單預設引用 library〉](../adr/0073-measure-form-derivation.md#表單預設引用-library只在改了-run-不覆寫的欄位時複製)；引用不隨 Library 即時更新，Refresh 與 Reset 的差別見 [ADR-0065〈固定來源與 Form library key〉](../adr/0065-cfg-editing.md#固定來源與-form-library-key)。

## 為什麼不為隱藏欄位複製

Chevron 等表單先複製兩條 CZ drive，才能隱藏 `freq` 並填零。Run 隨即用同一掃頻點覆寫兩條線，填零沒有影響，副本卻留下開表當時的校準，重新校準要再帶入初值。只改掃頻入口仍會留著其他未改值的 Xπ、Xπ/2 和 CZ 副本。全面查核按 Run 會不會用到被改的值分，不把開表和開始試調綁在一起。原本只為隱藏頻率而做的副本去掉，inline 選項仍隱藏執行時被覆寫的欄位。

CZ amplitude 的舊 guide 承諾 Open 給可編輯的 inline pulse，Constructive phase 也可能要換 carrier。兩者都能先引用，再明確複製試調；CZ amplitude 寫回依舊取該次 Run 的 pulse，不回頭讀現在的 library。

本題不改 Slot、轉 inline 或持久化機制。掃頻與固定頻率原由 two-qubit drive cfg 分別檢查，非通用 Slot 的規則。當時[掃頻 drive cfg 的 minor 變更](2026-11-24-swept-drive-cfg-minor.md)放寬 carrier 相等限制。使用者 11-24 追認五個入口升 minor 的代裁，見 [ADR-0063〈歷史 Load 與 cfg 版本〉](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)。後來 [CZ gate](2026-12-05-cz-gate-module.md#考慮過的選項與比較)恢復共同載波，只保留預設引用 library 的做法。原問答未入庫。
