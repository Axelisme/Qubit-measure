---
date: 2026-12-04
status: active
superseded_by: null
related:
  - ../../zcu_lab/v2/onetone/README.md
  - ../adr/0069-experiment-core-and-frontends.md
basis:
  repo_commit: 74e641e267570c923fc0b39eebc099a1c1af3674
  external_sources: none
---

# One-tone 頻譜擁有自己的分析選項

## 結論

採用實驗專屬的 `FreqExp.Options()`，不再繼承或接受共用的 `ResonanceOptions`。
[One-tone 的 Python 入口](../../zcu_lab/v2/onetone/README.md#freq-的-python-分析選項)記錄舊呼叫的改法。

## 問題

原先實驗與共用擬合器的欄位相同，呼叫者可直接把共用選項傳給實驗。
加入 [Two poles](2026-12-04-onetone-two-pole-analysis.md) 後，pole 數變成實驗自己的選擇。
共用選項無法表達這個選擇，但仍可從實驗入口走 One pole。

## 選項與取捨

可讓實驗繼續接受兩種型別，使直接傳共用型別的舊 notebook 不必修改。
也可只接受實驗型別，把需要的擬合設定交給原有 One pole 擬合器。
後者遵循 [ADR-0069](../adr/0069-experiment-core-and-frontends.md#核心與前端) 的實驗專屬選項，也保留既有數值工具的責任。

## 未採用的選項

不保留只為舊寫法服務的分流。模型、背景和 delay 欄位恰好相同，不代表共用型別能代表這個實驗的分析選擇。

## 留下的問題

沒有待定的相容路徑。這次裁決只收窄 `onetone/freq` 的 Python 輸入，不改共用型別、GUI 操作或寫回。

## 依據

2026-12-04，使用者：「这属于是巧合的偶合， 也就是原本只是刚好有一样的需求， 所以共用。这种东西的处理方式就是一旦有不同的需求， 那就要结偶合。所以我会认为只有第二种」。原始問答未入庫。
