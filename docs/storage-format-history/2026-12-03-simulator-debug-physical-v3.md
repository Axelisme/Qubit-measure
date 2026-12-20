# 模擬器 debug capture physical v3

**讀者：** operator、framework-dev、agent。辨認 v2 與 v3 的 debug capture，並選用能讀舊檔的工具版本。

從 `d2f225499` 起，`capture-*.json.gz` 的頂層 `"version":3` 取代 `"version":2`。
解壓可看到 `inputs`。該欄內的模型列只在有共同浴群組時寫 `coherence_groups`，保存各群組的有序躍遷線。
這次變更把 writer 的預設目錄移到 `simulator-debug/v3`，不覆寫 `simulator-debug/v2` 的檔案。
v3 後續路徑見 [guard 計數存檔格式](2026-12-08-simulator-debug-routing-guards.md)；現行格式見 [physical v4](2026-12-19-simulator-physical-v4.md)。
Capture 不會自動清除，可跨任務保留。

v3 reader 遇到 v2 manifest 會報 `unsupported frozen manifest version`。
要檢視舊檔，從使用 physical v2 的 checkout（例如 `5d54864c8`）執行 `tools/inspect_simulator_capture.py`，傳入原 capture 路徑。
沒有 v2 到 v3 的 capture 轉換器。需要重看含共同浴的 v3 capture 時，用 [v3 checkout](2026-12-19-simulator-physical-v4.md#舊檔怎麼讀)讀取。
可由 producer 重建的凍結量測場景與 debug capture 不同；場景重建見 [Frozen Engine scenes](../../tools/data/family_pareto/README.md)。

容器版本的裁定見 [ADR-0096〈凍結數值輸入與參考解交接〉](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)。
