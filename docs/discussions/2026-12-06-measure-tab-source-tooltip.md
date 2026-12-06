---
date: 2026-12-06
status: active
superseded_by: null
related:
  - 2026-11-22-presentation-rules.md
  - 2026-11-22-shared-presentation-facts.md
  - ../adr/0069-experiment-core-and-frontends.md
basis:
  repo:
    before_task: 2b401521ef0653905bce4bd5bb4c92d07a37523b
  external_sources: none
---

# 實驗 tab 的資料來源提示

## 結論

使用者選擇把資料來源放在頂層實驗 tab 的 tooltip。操作員不用先 Analyze，就能分辨本次 Run 與載入檔，看到已記錄的原始 Entry／Point 和完整 Run ID。規則見 [ADR-0069〈呈現規範〉](../adr/0069-experiment-core-and-frontends.md#呈現規範)。

## 問題

Analyze 完成後，面板在 adapter 摘要上方顯示 `Source` 與 `Run ID`。`Source` 的值是 adapter 名稱，無法辨認資料是本次 Run 還是由檔案載入。辨認結果前要多做一次 Analyze，兩行文字也占用看摘要的空間。

## 考慮過的選項與比較

- 保留 Analyze 的兩行。這延續[原呈現規範](2026-11-22-presentation-rules.md)，但無法在 Analyze 前查資料，也無法從 adapter 名稱分辨來路。
- 把來源移到 tab tooltip。保留完整 Run ID，不擠進 tab 標題。補上 Run／Load 分類及原始選擇，讓操作員在不同工作點檢視舊資料時，不會把目前綁定當成原始條件。

2026-12-06，使用者：「我自己的想法是，讓這些資訊，比如RunID顯示在這個tab的tooltip中，而不是analysis面板裡，內容可以討論一下要顯示什麼」。建議加入原始 Entry／Point 後，使用者回覆「同意」。

## 被否決的選項與理由

保留 Analyze 的固定兩行，仍須等分析結束才看得到身分。也不用目前工作點或檔案所在的資料夾填補缺值，因為它們不能證明原始選擇。

## 留下的問題

無。這次只調整 GUI 呈現位置。[原採集摘要](2026-11-22-shared-presentation-facts.md)與 MCP 的來源 Run ID 契約不變。

## 依據

使用者原始問答與舊畫面的離線驗收紀錄未入庫。實作與重跑入口見 [Measure Qt views](../../lib/zcu_tools/gui/app/measure/ui/README.md#experiment-tab-tooltip)及 [Analyze 元件情境](../../tests/gui/app/measure/ui/test_analysis_presentation.py)。
