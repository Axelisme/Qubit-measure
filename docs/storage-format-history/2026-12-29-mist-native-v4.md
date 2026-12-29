# MIST 與單發 MIST：Native major 4

**讀者：** operator、lab-author。核對 MIST 的持久 tag、量測陣列和舊檔讀取方式。

新 Run 寫 `zcu.container` 4.0。`/vars/<name>` 是獨立 dataset，`dims` 按 NumPy 順序。`/docs/cfg` 的版本不變。GUI 入口 `mist/power_dep/drive_freq` 的持久 tag 是 `mist/`，`mist/power_dep/single_trace` 的 tag 是 `mist/gain`；兩者不能互讀。

| Tag | cfg 版本 | 量測名稱與維度 | 座標 |
| --- | --- | --- | --- |
| `mist/flux_dep` | `3.0` | `data`：`(Flux value, Power)` | Flux 保留裝置設定值，不換算成磁通量子。陣列標 `a.u.`，原裝置單位由 cfg 的 `flux_unit` 指定。Power 是 probe gain（a.u.）。 |
| `mist/` | `3.0` | `data`：`(Pulse frequency, Pulse gain)` | Probe RF 存 Hz，Result 用 MHz。Probe gain 用 a.u.。 |
| `mist/gain` | `3.0` | `IQ sums`：`(Drive Power, IQ sums.Moment)`；只有平均的來源改存 `data`：`(Drive Power,)` | `Drive Power` 是實際 probe gain（a.u.）。 |
| `singleshot/mist/freq` | `4.0` | `Class counts`：`(Drive Freq, Class counts.Readout class)` | Probe RF 存 Hz，Result 用 MHz。 |
| `singleshot/mist/power` | `4.0` | `Class counts`：`(Drive gain, Class counts.Readout class)` | Probe gain 用 a.u.。光子數是分析座標。 |
| `singleshot/mist/power_freq` | `4.0` | `Class counts`：`(Drive gain, Drive Freq, Class counts.Readout class)` | Gain 在外軸，RF 在內軸。單位同上。 |
| `singleshot/mist/pre_freq` | `4.0` | `Class counts`：`(PrePulse frequency, Class counts.Readout class)` | 掃準備脈衝，不是 probe RF。存 Hz，Result 用 MHz。 |

`data` 為 complex128 平均 IQ。獨立 `mist/gain` Run 存 float64 同一批校正後的逐發總和；`IQ sums.Moment` 標明 `1`、`I`、`Q`、`I²`、`IQ`、`Q²`。平均由總和算出，不另存。MIST fluxdep workflow 的 `mist-excited.h5` 與 `mist-ground.h5` 仍只取平均，因此僅寫 `data` 和 `Drive Power`，不補發數或矩。

`Class counts` 為 float64，單位 `count`。`Class counts.Readout class` 明列 `g`、`e`、`other`；可選的 `Class counts.Readout class.Confusion matrix` 以真實類別為列、判讀類別為欄。可分類不代表有讀錯機率表，沒有就不存。陣列中的缺測 NaN 不補零。

## 舊檔與匯出

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。以下是歷史資料的離線判讀規則。舊 `mist/gain` 只有 `data` 時還原成平均；有 `iq_moments` 時先核對欄序與 gain 軸，再逐點從總和取平均。若該點發數缺測但舊平均有效，則保留舊平均。重存時 `data` 只在這些點有值，其他位置填 NaN。單發 MIST 使用舊 `counts` 的固定 `Population` 索引 0、1、2 還原類別；舊讀錯機率表仍只從同次 Run 的 cfg 取用。更早只有 `data` 或 `signals` 的比例檔沒有發數，不能作為 counts 載入。[Drive-frequency 的反序方陣限制](2026-11-01-mist-drive-frequency-axes.md)不變。

Labber 保留原通道。普通 MIST 寫 `data` 的平均 IQ，不寫矩；單發 MIST 寫 `counts`，保留數字索引 `Population`，不輸出字串標籤或讀錯機率表。Workflow 從 Native 4 trace 重新匯出 Labber `signal` 和 `success`。
