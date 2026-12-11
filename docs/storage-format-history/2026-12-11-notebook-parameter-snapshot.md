# Notebook 量測的目的地文件快照

**讀者：** operator、lab-author、framework-dev。查閱 Notebook 量測快照的欄位來源與舊檔讀取方式。

2026-12-11，`bc69e4a04` 讓 `NotebookExperiment.save_run(point, source=run)` 在 native `data.h5` 記錄使用者選定的目的地與文件快照。原先 Notebook 的 `docs/metadata.parameter_snapshot` 是 `null`，目前填入既有的 `ParameterSnapshot` 欄位。

| 欄位 | 來源 |
| --- | --- |
| `docs/metadata.snapshot.entry_name`、`snapshot.point` | Save 傳入的文件組。Global 的 `point` 為 `null`。 |
| `docs/metadata.parameter_snapshot.point` | 已提交的參數內容。 |
| `docs/metadata.parameter_snapshot.library` | 已提交的 library Specs。 |
| `docs/metadata.parameter_snapshot.aliases` | 已提交的原始 alias 表，依原順序保存字串、清單與 `$` 連結。 |
| `docs/cfg`、`docs/metadata.device_snapshot` | 同次 Run 所捕捉的設定與裝置讀值。 |

舊 `data.h5` 以檔內已有的 metadata 照常讀取。缺少文件快照時依既有契約使用空環境。呼叫 `SavedRun.save()` 重存時，沿用首次 Save 綁定的文件快照。

文件組編輯與存檔操作見 [Notebook adapter](../../lib/zcu_tools/notebook/README.md#共用實驗入口)。保存位置與歷史快照的責任見 [ADR-0063](../adr/0063-persistence-ownership.md)。
