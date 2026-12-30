# One-tone 與 Lookback 的 Native major 4

**讀者：** operator、lab-author、framework-dev。辨認這五個實驗的存檔格式，選擇舊檔讀取入口。

2026-12-29，以下 tag 開始寫入 `format="zcu.container"`、`format_version="4.0"`。`/vars/<name>` 是有 `dims` 和 `unit` 屬性的 dataset，不再是附軸 group。Tag 與 `docs/cfg` 的 `schema_version` 不變。

| Tag | Cfg 版本 | 座標與單位 | 量測 dataset 與 NumPy 維序 |
| --- | --- | --- | --- |
| `onetone/freq` | `3.0` | `Frequency`（Hz） | `IQ sums`: (`Frequency`, `IQ sums.Moment`) |
| `onetone/range_find` | `3.0` | `Frequency`（Hz） | `data`: (`Frequency`,) |
| `onetone/flux_dep` | `3.0` | `Flux device value`（a.u.）、`Frequency`（Hz） | `data`: (`Flux device value`, `Frequency`) |
| `onetone/power_dep` | `3.0` | `Power`（a.u.）、`Frequency`（Hz） | `data`: (`Power`, `Frequency`) |
| `lookback` | `4.0` | `Time`（秒） | `data`: (`Time`,) |

`Frequency` 是實際掃頻格點，Load 後用 MHz。`Time` 保留 ADC 取樣時間與觸發偏移，Load 後用 µs。Lookback 的 cfg 仍不保存已移除的 `initial_delay`。`Power` 保留 DAC gain，不轉成瓦。`Flux device value` 保留原數值，實驗分析用當次 cfg 的 bias 單位；獨立 Fluxdep 和 Dispersive 沿用保存軸的標籤及 `data` 變數名。

`IQ sums` 是 float64 同批 shot 總和。`IQ sums.Moment` 按 `1`、`I`、`Q`、`I²`、`IQ`、`Q²` 標列，Load 核對欄序。平均與協方差都從同一份總和推導。其他四項的 `data` 是 complex128 平均 IQ，Lookback 的值是 decimated ADC 樣本，不是積分點。缺測仍用 NaN。

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。窄掃 major 3 有總和的版面見 [`sums`](2026-12-27-onetone-freq-sums.md)；只有平均 `data` 時仍須走[離線重分析](../../migrations/README.md#reanalyze-mean-spectra-offline)，不補發數或矩。不搬移或改寫歷史檔。Labber 的複數 `data` 與軸、單位不變；窄掃只匯出推導的平均，不帶矩。

[回到歷程](INDEX.md)
