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

使用者 2026-11-23 要求查修無理由的複製。當時採用的分界是：只有表單實際改了 Run 不會覆寫的值，Open／Reset 才複製成 inline。試調先用 Convert to inline。11-24 使用者確認兩個 CZ 校準入口都預設用 ref。現行規則見 [ADR-0073〈表單預設引用 library〉](../adr/0073-measure-form-derivation.md#表單預設引用-library只在改了-run-不覆寫的欄位時複製)。

## 為什麼不為隱藏欄位複製

Chevron 等表單先複製兩條 CZ drive，才能隱藏 `freq` 並填零。Run 隨即用同一掃頻點覆寫兩條線，填零沒有影響，副本卻留下開表當時的校準，重新校準要再帶入初值。只改掃頻入口仍會留著其他未改值的 Xπ、Xπ/2 和 CZ 副本。全面查核按 Run 會不會用到被改的值分，不把開表和開始試調綁在一起。原本只為隱藏頻率而做的副本去掉，inline 選項仍隱藏執行時被覆寫的欄位。

CZ amplitude 的舊 guide 承諾 Open 給可編輯的 inline pulse，Constructive phase 也可能要換 carrier。兩者都能先引用，再明確複製試調；CZ amplitude 寫回依舊取該次 Run 的 pulse，不回頭讀現在的 library。

本題不改 Slot、轉 inline 或持久化機制。掃頻與固定頻率原由 two-qubit drive cfg 分別檢查，非通用 Slot 的規則。掃頻 cfg 放寬 carrier 相等限制，版號另見[掃頻 drive cfg 值域擴張](2026-11-24-swept-drive-cfg-minor.md)。原問答未入庫。
