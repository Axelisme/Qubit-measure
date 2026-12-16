**讀者：** framework-dev。建立進度列、更新數值，或提供自己的 backend。

# `zcu_tools.progress_bar`

從 `zcu_tools.progress_bar` 匯入 [`make_pbar`](interface.py)。呼叫時使用當前 context 的 factory；沒有指定就使用 [tqdm adapter](backend/tqdm.py)。需要指定呈現方式的呼叫端（例如 GUI session）用同檔的 `use_pbar_factory` 在一個區塊內安裝自己的 factory。

[`BaseProgressBar`](base.py) 的 `update(value=1)` 加上增量，`set_progress(value)` 設定絕對進度。如果已有絕對計數，直接用後者，不必先讀 `n` 再相減。`reset` 歸零，`refresh` 發布當前狀態。用 `close` 結束進度列，是否保留畫面由 backend 決定。每個 backend 都須提供 `total`、`n` 與 `desc`；停用顯示後如何計數見上方 tqdm adapter。

本套件不判定工作終局。見 [ADR-0072〈模組定位〉](../../../docs/adr/0072-module-boundaries.md#模組定位)及 [ADR-0066〈Runner 與工作 owner〉](../../../docs/adr/0066-operation-lifecycle.md#runner-與工作-owner)的 GUI 進度清理責任。Worker 怎麼把更新交給 GUI owner，見 [Session progress host](../gui/session/pbar_host.py)。
