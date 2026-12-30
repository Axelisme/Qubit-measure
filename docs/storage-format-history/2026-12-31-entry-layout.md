**讀者：** operator、lab-author、agent。舊 entry 的樣本、predictor 或分析結果，現在的程式讀不到時，從這裡查新位置。

# Entry 的目錄依用途重排

檔案內容和格式都沒變，只有位置變了：

| 舊位置（`result/<entry>/` 下） | 新位置 |
| --- | --- |
| `records/components/<Q>.jsonl` | `samples/<Q>.jsonl` |
| `predictors/` | `analysis/predictors/` |
| `dispersive/` | `analysis/dispersive/` |
| `t1_curve/` | `analysis/t1_curve/` |
| `fast_drag_designs/` | `analysis/fast_drag_designs/` |
| `records/` 的匯入報告，例如 `migration-report.json` | `records/import/` |
| `image/<名稱>/<Q>/`（Notebook 的圖） | `analysis/<名稱>/<Q>/` |
| `points/<point>/analysis_exports/`（MIST branch Notebook 的匯出） | `analysis/mist/Q1/<point>/` |

`records/` 只留 `ledger.jsonl` 和它的附件。現行的完整結構見 [entry〈目錄結構〉](../../lib/zcu_tools/resources/entry/README.md#目錄結構)。

2026-10-25 以前的匯入工具把樣本寫在 `samples/<Q>.jsonl`，位置和現在相同，但列裡只有 `dev_value`、`dev_unit`。這種列要[補上儀器名稱](../record-device-upgrades.md)。沒補就給 `fallback_frame`，每一列都會算成同一個磁通，而且不報錯。

## 舊資料處理

程式不讀舊位置。用[搬移工具](../../migrations/README.md#move-old-entries-to-the-current-layout)先預覽再搬。`image/` 只在 2026-12-30 到這次變更之間寫過，工具不搬，會列出來。`points/` 底下的 `analysis_exports/` 也不搬，而且不會列出，需要時手動搬。

沒搬就用新程式繼續量測時，新的樣本會寫進 `samples/<Q>.jsonl`，舊的留在原位。這時工具不合併，會回報目的地已有檔。
