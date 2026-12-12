# 量測參數快照不再寫入 names

**讀者：** operator、lab-author、framework-dev。查閱 Native Run 的 alias 紀錄和舊檔讀取方式。

自 `efea2f46e` 起，GUI 與 Notebook 為新 Run 建立的 `docs/metadata.parameter_snapshot` 不再含 `names`。快照仍記 `point`、`library` 與 `aliases`。GUI 原本在 `names` 寫空物件。Notebook 原本把它寫成 `null`。

Load 讀取舊 `data.h5` 時忽略 `parameter_snapshot.names`。`$alias` 與 `$alias.field` 只用檔內的 alias 表和參數內容，不讀目前 point 的檔案。沒有記錄 alias 表時，查 alias 會報未綁定。直接讀取元件路徑不受影響。

自 `3e066210a` 起，Notebook 的 `parameter_snapshot.aliases` 記目的地的 alias 表加本次 `save_run` 的覆寫，保留 `$` 連結與順序。解析出的名稱寫入 `docs/metadata.snapshot.roles`、ledger 的 `acquired.roles` 和 Labber comment，並用於預設檔名。以前 Notebook 寫的是目的地未覆寫的表，roles 留空。

既有欄位格式與通用 metadata 保真契約不變。不轉換舊檔，也不替舊 Run 補 roles。見 [ADR-0063](../adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)。
