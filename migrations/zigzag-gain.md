# 另存舊 Zigzag gain

**讀者：** operator、agent。預覽並另存可由現行 Load 讀取的舊 Zigzag gain 量測。

## 先預覽，再寫入

從 checkout 根目錄執行。列出每份來源 `data.h5` 的路徑，路徑含空白或括號時加引號。工具不掃目錄。選一個不在來源資料樹內的輸出目錄。

```bash
uv run --directory "$PWD" --no-sync -- python -m migrations.convert_zigzag_gain \
  --output-dir "/path/to/converted" "/path/to/first/data.h5" "/path/to/second/data.h5"
```

這個命令只讀。逐檔核對 JSON 的 `source` 和 `destination`。目的使用檔內 `run_id`，不是來源資料夾或檔名，路徑為 `<output-dir>/<run_id>/data.h5`。確認路徑和要另存的來源後，用同一條命令加 `--write`。工具不改來源、不更新歷史 ledger，也不覆寫輸出。

| 回報 | 如何處理 |
| --- | --- |
| `ready` | 來源可以另存。預覽不建目錄、不寫檔。 |
| `converted` | 到 `destination` 用現行 Zigzag gain 的 Load 開啟。 |
| `pending` | 看 `reason`。這一份不寫，其他可另存的來源不受影響。 |
| `conflict` | 重複 `run_id`、已存在的目的檔或擋住目的路徑的檔案／連結會停止整批，不先寫其他檔。換輸出目錄或移除重複的 CLI 來源後重做預覽。 |
| `write_failed` | 發布時 I/O 或容器驗證失敗，工具停止後續寫入。已另存的檔不回滾；排除故障後明確選剩餘來源重跑。 |

全部 ready 或 converted 時 exit 0。有 pending 時 exit 1。目的衝突或發布失敗時 exit 2。再次轉換已寫入的同一路徑會報衝突，不做 resume。執行時不要由其他程序改動來源或輸出樹。

## 查明 pending 原因

工具先看 `experiment`，再驗 `data_status`，最後才看 `cfg_status`。它只轉換 Container 3.x 中以 `twotone/ge/zigzag_sweep` 記錄的舊版 `signal`，該版用 `(Sweep value, Times)` 排列複數 IQ。另存的 IQ 按 `(Times, Sweep value)` 排列；`Times` 無損轉為 int64。Gain 座標和 IQ 數值不重新計算。

- `data_status: recognized` 表示已辨識舊版軸序、單位和 dtype。只有 `values_checked: true` 表示已讀取資料並確認座標可保真轉換。CFG 無法解碼時，可能只辨識了版面，還未核對實際座標。
- `cfg_status: missing` 或 `invalid` 時，保留來源。工具不補 cfg。只知道實驗家族和資料版面，不代表知道掃 gain、freq 還是 length。
- `cfg_status: unresolved` 表示沒有唯一的歷史 `sweep.gain` 證據。工具不猜子型，也不轉 freq 或 length。其他 cfg 類型或 schema major 不在這一批，回報 `unsupported`。
- `cfg_status: unavailable` 表示原始 `LegacyLabberCfg` 1.x envelope 可保留，但不是現行 cfg 型別。Load 會交付量測 Result 和 cfg 不可用的原因。不能用這份 cfg 重跑，或執行需要 cfg 的分析。工具不改寫舊參數，也不套現行預設。

其他舊版面不在此工具範圍。保留原檔，必要時用當時的版本讀取。

## 退休工具

確認要用的轉換檔可由現行 Load 開啟，且不再有待另存的來源後，可刪除 `migrations/convert_zigzag_gain.py`、對應的 `tests/migrations/test_convert_zigzag_gain.py` 和本指南。移除 [migrations README](README.md) 的入口與說明段，保留歷史討論並註明工具已退休。正常 Load 不依賴它。不因退休工具刪原檔或 ledger。
