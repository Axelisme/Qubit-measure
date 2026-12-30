**讀者：** lab-author、framework-dev。核對 JPA 的 Native 欄位、舊檔讀取與 Labber 通道。

# JPA 保存具名陣列

六個 JPA 入口以 `RunSpec` 寫入 `format="zcu.container"` major 4。實驗 tag 和 `cfg_schema_version: 3.0` 不變。`/vars/<name>` 是獨立 dataset，以下維度依 NumPy 索引順序排列。座標 dataset 的唯一維度與其名稱相同。`JPA Output` 和 `Iteration` [不另存座標](2026-12-30-native-fixed-dimensions.md#固定座標不再另存)。

| Tag | 座標與保存單位 | 量測值與維度 |
| --- | --- | --- |
| `jpa/freq` | `JPA Frequency`，Hz | `data`，g/e separation score，`(JPA Frequency,)` |
| `jpa/power` | `JPA Power`，dBm | `data`，g/e separation score，`(JPA Power,)` |
| `jpa/flux` | `JPA Flux value`，a.u. | `data`，未平滑的 g/e separation score，`(JPA Flux value,)` |
| `jpa/check` | `JPA Output`，依序是 Off、On；`Frequency`，Hz | `data`，複數平均 IQ，`(JPA Output, Frequency)` |
| `jpa/flux_onetone` | `JPA Flux value`，a.u.；`Readout frequency`，Hz | `data`，複數平均 IQ，`(JPA Flux value, Readout frequency)` |
| `jpa/auto_optimize` | `Iteration`，從 0 起的索引 | `jpa_flux`（a.u.）、`jpa_freq`（Hz）、`jpa_power`（dBm）、`jpa_phase`（`index`）、`snr`（a.u.），五欄都是 `(Iteration,)` |

`data` 的單位一律為 a.u.。頻率在 Result 中用 MHz，在檔案中用 Hz。偏壓數值不縮放，也不從 cfg 推定存檔單位。`jpa_phase` 是 `int32` 的搜尋階段，不是脈衝相位。未取得的量測值保留 NaN；未評分的搜尋候選不當作已量測點。檔案不另存三階 IQ 總和，也不把平滑曲線或顯示用幅值當成量測值。

## 舊檔怎麼讀

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。離線匯入保留原對照。Auto optimize 舊檔的五個 grouped 變數必須對齊同一個 iteration 長度。偏壓單位為 `A` 的舊 grouped 變數不符合原單位契約。新版不批次轉換或覆寫舊檔，也不從名目設定補缺值。

Labber 繼續匯出前五個入口的 `data` trace 或網格；Auto optimize 則在同一個 iteration 網格匯出原來五條通道。Labber 不作為 Native Load 輸入。
