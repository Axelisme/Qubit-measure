**讀者：** framework-dev、agent。拿到舊的完整 Run 計時批次時使用。

# 完整 Run 計時的批次改為第 5 版

2026-12-30 起，`tools.experiment_wall_time` 在原目錄續跑，批次因此多記兩項設定，報表少了沒有場景用到的欄位。

| 檔案 | 改變 |
| --- | --- |
| `batch.json` | `format_version` 由 4 改 5，多 `workers` 和 `row_timeout_s` |
| `report.json`、`row.json` | 少 `extrapolation`、五個 `extrapolated_*`、`rejected_evaluations`、`unreached_evaluations`、`workload_issue`、`reused`，以及狀態 `not_runnable` |
| `case-inputs.json` | 不再收 `extrapolation`、`ftf_exclusion` 和 `metric.kind: evaluation`。原有 88 個場景都沒有用到 |

第 4 版以前的批次不轉換，現行工具不續跑，也不重建它們的報表。Git 歷史還在時，可用批次裡記的 commit 執行 `--report-only`。已經產生的 `report.json` 和 `summary.md` 照樣能讀。

第 3 版以前的核心秒數不含建物理模型，不能和第 4 版以後的數字比較。
