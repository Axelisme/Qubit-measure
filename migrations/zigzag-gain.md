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
| `unsupported` | 來源超出工具範圍，例如證據指向 freq 或 length。不寫入。 |
| `pending` | 缺唯一 gain 證據或缺 cfg。不寫入，也不靠目前預設補值。 |
| `failed` | 看 `reason` 分辨來源格式／I/O、目的衝突或發布失敗。來源讀取失敗只阻擋該檔。 |

全部 ready 或 converted 時 exit 0。有來源不能另存時 exit 1，仍可寫其他 ready 來源。目的衝突或發布失敗時 exit 2。
重複 `run_id`、已存在的目的檔或擋住目的路徑的檔案／連結會在開寫前停止整批。發布中失敗會停止後續寫入，已轉出的檔不回滾。排除故障後明確選剩餘來源重跑，本工具不做 resume。執行期間不要由其他程序改動來源或輸出樹。

## 判讀辨識與檢查結果

`source_tag` 記檔內 experiment tag。工具只支援 Container 3.x 的 `twotone/ge/zigzag_sweep`，其歷史 `vars.signal` 按 `(Sweep value, Times)` 排列複數 IQ。
另存的 Native major 4 檔將複數 IQ 轉置為 `Signal(Times, Gain)`。次數無損轉為 int64，IQ 和 gain 不重算。文件保留歷史內容，只更新 metadata 的實驗 tag。檔頭改為 4.0，保留其他根屬性。

**跨版另存範圍。** 使用者 2026-12-29 裁定，另存只轉量測值、座標與歷史紀錄。其餘變數、不透明子樹和指向舊路徑的連結留在原檔。要查這些內容請開原檔，勿以另存檔取代原檔。

- `data_status: recognized` 確認舊版軸序、單位和 dtype。`values_checked: true` 表示已讀取 IQ 並確認座標可保真轉換。就算 cfg 壞掉，這些結果也不會消失。
- `target_tag` 有值表示 `LegacyLabberCfg` 1.x 的掃描資訊唯一指向 gain。確認目標不代表能寫檔。若 cfg envelope 或整檔無法由正常 Load 處理，工具不發布。
- `cfg_status` 分別回報未檢查、缺失、損壞、不支援、證據不足、已辨識或 Load 判斷。辨識到 gain 但還沒完成整檔檢查時顯示 `recognized`。
- `cfg_status: unavailable` 表示保留的 cfg envelope 合法，但不是現行 cfg 型別。Load 交付量測 Result 與 `cfg_issue` 描述的原因。可以用原始掃描軸分析量測；不能用這份 cfg 重跑或執行需 cfg 的分析。歷史重複 gate 不明時不補成 X180 或 X90。

其他舊版面不在此工具範圍。保留原檔，必要時用當時的版本讀取。

## 退休工具

確認要用的轉換檔可由現行 Load 開啟，且不再有待另存的來源後，可刪除 `migrations/convert_zigzag_gain.py`、對應的 `tests/migrations/test_convert_zigzag_gain.py` 和本指南。移除 [migrations README](README.md) 的入口及 [Zigzag gain guide](../zcu_lab/v2/twotone/zigzag_scan/guide.gain.md) 的操作連結。保留歷史討論並註明工具已退休。正常 Load 不依賴它。不因退休工具刪原檔或 ledger。
