---
date: 2026-12-04
status: active
superseded_by: null
related:
  - ../adr/0083-program-macros-and-timelines.md#首發等待屬於-program
  - 2026-10-13-measure-form-redesign.md
  - 2026-11-20-experiment-naming-and-display.md
  - 2026-11-22-two-qubit-native-axis-cutover.md
basis:
  repo:
    discovery: 43b169fed855682a99f863c81bb4f3d117f6a0d6
    catalog_baseline: 2658b7de0fe6590e82e7799223ac84bdebebc678
---

# Lab 從實驗 cfg 移除首發等待

## 結論

使用者 2026-12-04 裁定 Lab 不把 `initial_delay` 當實驗參數。Program／QICK 保留能力，一般實驗沿用 builder 的 1.0 µs，確定不需要等待的實驗在取數程式寫 0.0 µs。使用者把從 `relax_delay` 推導首發等待判為實作 bug，也裁定移除。[ADR-0083〈首發等待屬於 Program〉](../adr/0083-program-macros-and-timelines.md#首發等待屬於-program)記現行規則；[Program 的原生建構參數](../../lib/zcu_tools/program/v2/README.md#原生寫法與具名-timeline)分別說明首發和每發後的等待。

## 為什麼只從表單藏起來不夠

當時用合成 point 與 alias 離線生成整份 Measure catalog。116 個入口中，22 個在表單顯示該欄位，14 個在 cfg 宣告、表單卻隱藏，另有讀出鏈沒宣告欄位卻把每發後等待拿來當首發等待。只藏欄位仍會讓 Notebook 和 workflow 傳入、新 Run 保存；加另一個同義欄位也一樣。因此從 cfg 移除，不讓框架替[由 cfg 推導的表單](2026-10-13-measure-form-redesign.md)特判。調整每發之後的等待不應改到第一發。也不一律改成零：受影響的 cfg 原預設為 1.0 µs，刪欄位不該連量測時序一起改。原問答與盤點未入庫。

## 舊 Run 如何讀

不加舊 cfg reader、alias 或遷移。若只去掉舊 key 再按新版欄位驗回，會遺失當時指定的等待，也無法保證新版 Analyze 適用。這次沿用[實驗 cfg 改名的先例](2026-11-20-experiment-naming-and-display.md#改實驗-cfg-名稱時怎麼處理舊-run)，只有實際移除持久欄位的實驗升 cfg major。這不是[原生結果軸切換](2026-11-22-two-qubit-native-axis-cutover.md)，不改 key、tag、變數或軸。相容的 Result 和 metadata 仍能 Load，需要歷史 cfg 才能做的 Analyze 用能還原它的舊版。不改寫舊檔或打包舊環境；現行讀法見 [ADR-0063〈歷史 Load 與 cfg 版本〉](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)。
