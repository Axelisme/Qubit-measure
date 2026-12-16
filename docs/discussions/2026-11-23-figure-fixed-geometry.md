---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0092-experiment-figure-presentation.md#圖以固定存檔幾何排版
  - 2026-11-22-data-figure-reading.md
  - 2026-11-22-ge-gate-split-from-diagnostic.md
basis:
  repo_commit: f9535d8ddb0a0377f2ccd373aa278b5288dc3d42
  external_sources: none
---

# 圖磚沿用存檔幾何

## 結論

2026-11-23，使用者選擇讓所有圖磚與 Data 閱讀面都使用 12×9 in 的存檔排版，整張圖等比縮放，空處留白。字可跟著整張圖變小，換取同一張圖在不同畫面保持版面。現行分工見 [ADR-0092〈圖以固定存檔幾何排版〉](../adr/0092-experiment-figure-presentation.md#圖以固定存檔幾何排版)。

## 為什麼只縮放，不重排

舊圖磚各自依長寬拉伸並重排。換頁或調視窗就會換版面，寬磚可能拉扁圖。[GE 的 360×375 px 離線參考磚](2026-11-22-ge-gate-split-from-diagnostic.md)曾出現碰字。只改 R7 不改 GUI，仍會依各磚重排；重排後再加大字也會占圖面。採存檔的 4:3 排版，窄、寬磚只是留白方向不同，圖內的位置不變。

前一天的 [Data 讀圖設計](2026-11-22-data-figure-reading.md)考慮到 Save 頁可能很窄，採同頁閱讀，使用者覆核保留入口。這次保留分組縮圖和 `View figure`，取代依閱讀尺度重繪、不縮小字級、放不下就捲動的機制。原 R7 要在各 GUI 面按實際尺寸驗版面，這次改為只在存檔 PNG 驗字級、刻度、圖例；GUI 各面改驗整圖等比嵌入、留白與無裁切。

## 依據與限制

原始討論未入庫。互動畫布縮放後還得確認點擊與縮放對準資料座標；各實驗自身的版面缺口不是這次裁決範圍。查[現行 R7 的兩種驗收](../../zcu_lab/v2/figure-style.md#r7在固定存檔幾何檢查版面)與 [Measure 的 Data 閱讀及圖磚](../../lib/zcu_tools/gui/app/measure/README.md#figure-presentation)。
