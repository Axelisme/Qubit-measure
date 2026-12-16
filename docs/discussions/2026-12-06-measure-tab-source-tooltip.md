---
date: 2026-12-06
status: active
superseded_by: null
related:
  - 2026-11-22-presentation-rules.md
  - 2026-11-22-shared-presentation-facts.md
  - ../adr/0092-experiment-figure-presentation.md#呈現規範
basis:
  repo:
    before_task: 2b401521ef0653905bce4bd5bb4c92d07a37523b
  external_sources: none
---

# 實驗 tab 的資料來源提示

## 結論

2026-12-06，使用者決定把 Run／載入來源、原始 Entry／Point 和完整 Run ID 移到頂層實驗 tab 的 tooltip。沒有記錄的原始欄位不補。Analyze 保留實驗摘要，MCP 的來源 Run ID 契約不變。

## 為什麼移出 Analyze

舊面板在 adapter 摘要上方有 `Source` 和 `Run ID` 兩行。操作員必須先做 Analyze 才看得到，而且 `Source` 填的是 adapter 名稱，不能區分本次 Run 和載入檔。保留兩行可沿用[原呈現規範](2026-11-22-presentation-rules.md)，卻延續這些問題，也占用摘要空間。Tooltip 不必把完整 Run ID 塞進 tab 標題。

Tooltip 可在分析前查來源，切換工作點後也能辨識舊資料。當時不採用目前的 Entry／Point 或載入檔所在的資料夾補缺值，因為兩者都不能證明原始選擇。

## 依據

當時的問答和離線驗收未入庫。查[現行的來源與分析摘要分工](../adr/0092-experiment-figure-presentation.md#呈現規範)、[tooltip 的來源欄位與缺值規則](../../lib/zcu_tools/gui/app/measure/ui/README.md#experiment-tab-tooltip)及[MCP Analyze 的來源 Run ID](../../lib/zcu_tools/gui/app/measure/remote/README.md#analysis-presentation)。[未改動的採集摘要](2026-11-22-shared-presentation-facts.md)另有討論。
