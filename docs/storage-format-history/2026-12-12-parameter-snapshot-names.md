# 量測參數快照不再寫入 names

**讀者：** operator、lab-author、framework-dev。查閱 Native Run 的 alias 紀錄和舊檔讀取方式。

自 `efea2f46e` 起，GUI 與 Notebook 為新 Run 建立的 `docs/metadata.parameter_snapshot` 不再含 `names`。快照仍記 `point`、`library` 與 `aliases`。GUI 原本在 `names` 寫空物件。Notebook 原本把它寫成 `null`。

Load 讀取舊 `data.h5` 時忽略 `parameter_snapshot.names`。`$alias` 與 `$alias.field` 只用檔內的 alias 表和參數內容，不讀目前 point 的檔案。沒有記錄 alias 表時，查 alias 會報未綁定。直接讀取元件路徑不受影響。

不轉換舊檔，也不改 `docs/metadata.snapshot.roles` 或 ledger 的 `acquired.roles` 格式。原有的通用 metadata 保真契約不變。見 [ADR-0063](../adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)。
