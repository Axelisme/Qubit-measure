---
date: 2026-11-23
status: active
superseded_by: null
related:
  - 2026-11-22-presentation-rules.md
  - ../../zcu_lab/v2/figure-style.md#r8圖型對應資料
  - ../../zcu_lab/v2/experiment-authoring.md
basis:
  repo:
    main: 2b8f628c31a181dfd9fe187859408c9f4d236c7e
  external: []
---

# Live 圖不重複顯示 GUI 進度

## 結論

使用者 2026-11-23 裁定 v2 Live 圖全面移除輪次、累積 shot、完成比和目前階段序號，執行進度由 GUI progress bar 顯示。取數、圖更新頻率、存檔、Analyze 和 progress bar 都不改。現行規則見[實驗呈現指南 R8](../../zcu_lab/v2/figure-style.md#r8圖型對應資料)，作者接線見[〈圖的建立、顯示與更新〉](../../zcu_lab/v2/experiment-authoring.md#圖的建立顯示與更新)。

## 為什麼收回 Live 的例外

當時有圖把 `Averaging round 3 / 10`、累積 shot 或第幾個 train 放進標題。同日稍早，使用者曾同意延續前一日 R8 的 Live 例外：圖可標明已完成部分、累積 shots 和目前估計值（舊 `figure-style.md` 見 Git `5832fe323`）。後來使用者指出 GUI 已有 progress bar，圖上再報一次不會解釋曲線。只刪輪次和 shot、留下階段序號也不行，因為序號仍報執行到哪。使用者因此改選全部拿掉。

圖仍要說明所畫的資料。Lookback 的 `Full ADC window per shot` 說明每筆的時間範圍；JPA 色階說明各點來自哪類搜尋，不是報目前跑到哪階段；目前最佳分數也用於判讀結果，不算進度。原問答未入庫。
