**讀者：** operator、lab-author。核對 Mux 頻譜與 flux map 的 Native 讀回及 Labber 匯出。

# Mux 頻譜與 flux map 的 Native major 4

新 Run 寫 `format="zcu.container"`、`format_version="4.0"`。tag 和 `cfg_schema_version` 沒有變。原版平均 IQ 仍是量測值；不另取逐發資料或保存矩。檔案用 Tone 保存原始零基索引，順序取自當次 participants。沒有量到的 IQ 保持 NaN。

| tag | cfg 版本 | 頻率座標（磁碟單位 Hz） | 訊號維度（磁碟單位 a.u.） |
| --- | --- | --- | --- |
| `mux/onetone` | 4.0 | `Frequency offset`：`(Frequency offset,)`，名目讀出偏移 | `(Frequency offset, Tone)` |
| `mux/twotone_spectrum` | 5.0 | `Drive frequency`：`(Tone, Frequency point)`，量化後絕對驅動頻率 | `(Tone, Frequency point)` |
| `mux/onetone_flux_global`、`mux/onetone_flux_local` | 6.0 | `Frequency`：`(Tone, Frequency point)`，名目絕對讀出頻率 | `(Tone, Flux point, Frequency point)` |
| `mux/twotone_flux_global`、`mux/twotone_flux_local` | 6.0 | `Frequency`：`(Tone, Frequency point)`，量化後絕對驅動頻率 | `(Tone, Flux point, Frequency point)` |

每個頻率陣列在 Result 中用 MHz。訊號 dataset 都叫 `Signal`，存 complex128。Flux map 的 `DC value` 以 `(Tone, Flux point)` 保存計畫的偏壓座標，不沿頻率軸展開。原值不換算，dataset 單位標記為 `native`；可用的 cfg 指明 A、V 或 native。頻率也不沿 bias 軸重複。

## 歷史 Load

從同一實驗入口讀受支援的 major 3。舊 One-tone 將訊號和兩軸放在 `data`；舊 Two-tone 用 `coordinates` 和 `signals`；舊 flux map 用 `flux_values`、`frequencies` 和 `signals`。由 [RunSpec 的歷史宣告](../../lib/zcu_tools/experiment/README.md#讀寫明確路徑)按檔頭版本選讀，不靠陣列形狀猜格式。cfg 不相容時仍可讀有效的 Result；不從目前表單補 cfg。One-tone 的重新擬合仍需要可讀的原 cfg。舊檔保留原樣，不批次轉檔。既有 [Labber 離線匯入](../../migrations/README.md#legacy-resultdatabase--native-storage)仍用歷史 mapping。

## Labber 衍生輸出

One-tone 保留一個 `data` log，以 Tone 和共用偏移為步進軸。Two-tone 頻譜保留共用 `(Tone, Point)` 格點的 `coordinates`、`signals`；`coordinates` 逐 tone 記錄 Hz，並不要求所有 tone 的頻率格點一致。Flux map 保留 `flux_values` 與 `frequencies` 兩個座標 logs。每個 tone 的訊號在各自的 `signals_0`、`signals_1` 等 log，依當次 Tone 的順序對應。逐列用座標 log 和點索引對照；匯出不把非等距或異質格點改成共用等距軸。Labber 不重組 flux map，也不是 Native Load 的來源。

[回到歷程](INDEX.md)
