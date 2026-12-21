# 模擬器 debug capture guard 計數

**讀者：** operator、framework-dev、agent。辨認包含 guard 計數的 capture，讀取舊檔時區分未知與零。

從 `8444449d6` 起，`capture-*.json.gz` 的每筆輸入 metadata 以
`capture_metadata_version: "routing-guards-v1"` 識別新版。
頂層 physical `version` 仍為 3。

`guard_failed_by_family` 記錄已完成且精度檢查未過仍照跑的邏輯段。
`guard_unchecked_by_family` 記錄已完成且明示略過精度檢查的邏輯段。
兩個欄位直接取自同一次 evolve 的 `PathDiagnostics`，telemetry 關閉也會記錄。
同一 `capture_id` 的每筆 batch 重複記錄整次 evolve 的計數，不要跨 batch 加總。
`{}` 表示已知沒有這類段。`null` 表示未知，例如 evolve 未正常完成。
新版的 `routes[].candidates[].guard` 以 `unchecked` 記錄明示略過精度檢查，不記成 `accepted`。
逐列選路只存於 capture；routing telemetry 以 `guard_unchecked_by_family` 分開計數。

這一版寫在快取根的 `simulator-debug/v3/routing-guards-v1`。
把舊 physical v3 的檔案或目錄傳入
[`tools/inspect_simulator_capture.py`](../../tools/simulation-run.md#simulator-capture-inspection)
即可讀取，需用 [v3 checkout](2026-12-19-simulator-physical-v4.md#舊檔怎麼讀)。舊檔沒有 metadata 版本與計數，讀取時顯示 `null`。工具不改舊檔，也不重跑精度檢查來補值。
更早的 physical 格式仍需[對應版本的工具](2026-12-03-simulator-debug-physical-v3.md)。
