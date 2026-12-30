**讀者：** operator、framework-dev、agent。查單次 Run 的註解、Labber 檔、圖和 ledger 從何時改變，以及舊檔怎麼處理。

# 單次 Run 重存時覆寫同一份檔

GUI 和 Notebook 保存單次 Run 時，每個檔的位置只決定一次，重存覆寫原檔。Workflow 匯出 Labber 用該次執行記下的開始時間和 run ID 算位置，重新匯出也覆寫原檔。Native 仍是 major 4，實驗 cfg 的版本不變。

| 檔案 | 之前 | 現在 |
| --- | --- | --- |
| `data.h5` | 沒有註解 | 多一份文件 `docs/comment`，內容是 `{"text": "cooldown 7"}`；沒寫註解時是空字串 |
| Labber 檔 | 每重存一次多一份，第二份起檔名加 `_1`、`_2`；資料夾和檔內時間是存檔當時 | 只有一份；資料夾是量測開始的當地日期，comment 的 `timestamp` 和 log 的建立時間是量測開始時間 |
| 圖 | Run 目錄一份，工作點或 entry 的 `figures/` 再一份副本 | 只有 Run 目錄的 `figures/` |
| Ledger 的 `saved` 事件 | 每個檔另記 `member`、`format`；事件可有 `labber_path`；`artifact` 是 `measurement_data`、`results` | 每個檔記 `artifact`、`path`、`status`、`error`；`artifact` 是 `data`、`analysis`、`post_analysis` |

圖和分析 JSON 的檔名不變。用預設名稱的 Run 目錄也不變。自訂名稱以前由命名函式決定要不要放 run ID，現在一律由框架接在後面，例如 `onetone_R1_20261230T020000Z-a1b2c3`。

## 如何辨識

`data.h5` 有 `docs/comment` 就是新檔。Labber 檔名以 `_1` 之類的數字結尾時，通常是舊版重存的另一份；內容和同一個 run ID 的其他 Labber 檔來自同一次量測。

## 舊資料處理

不轉檔，也不刪舊檔。

- 舊 `data.h5` 照常載入，註解是空的。當時的註解在 Labber 檔的 comment 裡。
- 舊 ledger 照常讀取，多出的欄位略過。
- 舊的圖副本和多份 Labber 留在原處，不再更新。

位置與覆寫的規則見 [ADR-0063〈Run 輸出位置與 writer 權責〉](../adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)。
