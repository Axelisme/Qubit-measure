**讀者：** framework-dev、agent。拿到舊的模擬器比較報表，或要讀新的逐筆紀錄時使用。

# 模擬器比較改存逐筆紀錄

2026-12-30，`6bd0dad8a` 刪除 Family Pareto 和成對比較兩個工具，由 `tools.compare_algorithms` 取代。

| 資料 | 識別 | 處理 |
| --- | --- | --- |
| 新的逐筆紀錄 | `.jsonl`，每行有 `event`，第一行是 `start`，完整的檔以 `end` 結尾 | 用 `compare_algorithms --show` 重印所有表。 |
| Family Pareto 的完整矩陣、進度檔和單場景摘要 | 矩陣 `schema_version: 2`，摘要 `schema_version: 1` | 不轉換，現行工具讀不了。Git 歷史還在時，可用 `6374a1368` 讀。 |
| 成對比較的報表 | `protocol_version: 3`，報表 `schema_version: 1` | 同上。 |

逐筆紀錄存每次演化的秒數、誤差和選路統計，不存 density。欄位見 [`_compare_report.py`](../../tools/_compare_report.py)。
