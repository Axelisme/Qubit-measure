**讀者：** operator、lab-author、framework-dev、agent。查 readout 新增積分權重後，library 與 Run 的新舊檔怎麼讀。

# Pulse readout 新增 `weights`

`readout/pulse` 多了選填欄位 `weights`，內容是 arb 資產引用，例如 `weights: {style: arb, data: q1_ro_weight}`。其他欄位沒有改名或移除。

- **Library**：`library.yaml` 的容器版本不變。沒設權重的 readout 不寫 `weights`。
- **Run**：`docs/cfg` 裡每個 pulse readout 都有 `weights`，沒設時是 `null`，有設時含資產的 `data` 與 `path`，不含權重樣本。
- **版號**：各實驗的 `cfg_schema_version` 不變，只看版號分不出檔案有沒有這個欄位，要看 cfg 裡有沒有 `weights`。這是只限此欄位的例外，見 [ADR-0074〈積分權重隨 readout 保存〉](../adr/0074-flat-readout-module.md#積分權重隨-readout-保存)。

## 舊檔與舊程式

舊 library 和舊 Run 不必轉換，缺少的 `weights` 視為留空，也就是均勻積分。

舊程式讀新檔時：

- Library 裡有設權重的 readout 會因未知欄位而無效，其他條目照讀。**舊程式只要改動這份 library 並存檔，就會把這些 readout 從檔案刪掉。** 開始使用 `weights` 前，先更新所有會寫同一份 library 的 checkout。
- Run 照讀，但舊程式會忽略 `weights`。此時顯示的 cfg 看不出 IQ 已經加權，要用本次變更以後的版本查。
