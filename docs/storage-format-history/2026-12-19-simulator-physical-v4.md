# 模擬器凍結輸入 physical v4

**讀者：** framework-dev、agent。辨認凍結場景、debug capture 與參考解的版本，選對讀取工具。

模擬數值輸入及 `capture-*.json.gz` 的頂層 `version` 是 `4`。每筆 drive track 都帶精確的 `phase_reference_ns`。有原始 tick 的來源也寫 `exact_timing`；未保留原始 tick 的場景省略它。相位的單位、分數格式與參考解身分見 [Evolution 的凍結契約](../../lib/zcu_tools/simulate/evolution/README.md#frozen-numeric-inputs-and-references)。

## 舊檔怎麼讀

現行工具讀不了 v3 及更早的物理容器，也不會改寫原檔。Git 歷史還在時，可從 `5ff5cae50` 的 checkout 執行 `tools/inspect_simulator_capture.py`，明示原 capture 路徑來讀 v3 capture。較舊容器見 [physical v3 格式歷程](2026-12-03-simulator-debug-physical-v3.md)。

Git 追蹤的 v3 場景另發 v4。轉換只補 `[0, 1]` 參考，不補已遺失的 tick，不重算原相位、模型、metadata 或參考解。未追蹤的歷史場景不轉換。v3 索引與場景檔已在 2026-12-30 刪除，見[場景 metadata 的變更](2026-12-30-scene-metadata.md)。索引只列已發布的 v4 場景，位置見 [Engine 場景庫](../../tools/data/family_pareto/README.md#數值與容器契約)。

相位原以整發零點為準，v4 的零參考定義同一個 Hamiltonian。參考解的粗細容差與收斂界不變，所以已核對相同身分的檔可原樣讀取。沒有可核對的快取時只回報缺件，不因容器換版而求解。
