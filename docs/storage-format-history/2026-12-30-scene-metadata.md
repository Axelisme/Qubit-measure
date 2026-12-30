**讀者：** framework-dev、agent。拿到舊的凍結場景檔，或比對場景識別碼時使用。

# 凍結場景的 metadata 只留兩個欄位

2026-12-30 起，凍結場景檔的 metadata 固定是兩個欄位，缺一個或多一個都拒讀。

| 欄位 | 內容 |
| --- | --- |
| `category` | `synthetic` 或 `real`，決定列在哪份 index、用哪個參考解 solver |
| `default` | 不指定場景時要不要量 |

拿掉的欄位沒有程式會讀。`expected_families`、`expected_routes`、`companions` 和 `companions_by_target` 原本只給已刪除的比較工具用。`reason` 和 `manifest` 是給人看的用途與脈衝參數，現在看場景函式的 docstring 和內容。`metadata` 是空的。

| 資料 | 處理 |
| --- | --- |
| 入庫的 30 個場景 | 已換成新 metadata。物理數值照抄舊檔，`physical_sha256` 和 `oracle_sha256` 不變，所以參考解照用。`metadata_sha256` 和檔名改變。 |
| 共用快取裡同名的舊檔 | 不轉換。index 不再指向它們，用發布命令重建。 |
| physical v3 的場景檔與索引、沒有入庫數值的場景 | 已刪除，不能再量。 |

物理數值的容器仍是 [physical v4](2026-12-19-simulator-physical-v4.md)。場景的宣告方式見[新增一個場景](../../tools/simulation-benchmark.md#新增一個場景)。
