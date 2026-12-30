# 單發 Rabi 與 T1：Native major 4

**讀者：** operator、lab-author。查單發 Rabi 和 T1 的保存欄位、Labber 匯出與舊檔限制。

六個入口新寫 `zcu.container` 4.0。各掃描座標與量測值是 `/vars/<name>` 的 dataset，`dims` 依 NumPy 軸序列出。持久 tag 和 `/docs/cfg` 的 `cfg_schema_version` 不變。

| Tag | cfg 版號 | 量測陣列與軸序 | 座標與存檔單位 |
| --- | --- | --- | --- |
| `singleshot/amp_rabi` | 3.0 | `Signal`：`(Gain, Shot Index)` | `Gain`：a.u.；`Shot Index`：無單位 |
| `singleshot/len_rabi` | 4.0 | `Signal`：`(Length, Shot Index)` | `Length`：s；`Shot Index`：無單位 |
| `singleshot/t1` | 5.0 | `Class counts`：`(Time, Initial State, Class counts.Readout class)` | `Time`：s，自由演化時間 |
| `singleshot/t1/t1_with_tone` | 5.0 | `Class counts`：`(Time, Initial State, Class counts.Readout class)` | `Time`：s，固定 tone 暴露時間 |
| `singleshot/t1_tone_sweep/gain` | 6.0 | `Class counts`：`(Gain, Initial State, Time, Class counts.Readout class)` | `Gain`：a.u.；`Time`：s |
| `singleshot/t1_tone_sweep/freq` | 6.0 | `Class counts`：`(Frequency, Initial State, Time, Class counts.Readout class)` | `Frequency`：Hz；`Time`：s |

Rabi 保存 complex128 raw IQ，單位 a.u.。Shot 索引從 0 起，[不另存座標](2026-12-30-native-fixed-dimensions.md#固定座標不再另存)。Load 把秒還原為 µs，把 Hz 還原為 MHz。

T1 保存 float64 計數，單位 count。`Initial State` 只是維度名稱，不另寫座標 dataset。兩種準備依序是不施加 π（索引 0）和施加 π（索引 1）。這個維度長度不是 2 就拒讀。`Class counts.Readout class` 保存當次欄序；普通 T1 和固定 tone 不從欄數推判第三類。Gain／Freq tone sweep 要求 g/e/Other。`Class counts.Readout class.Confusion matrix` 只在有表時保存，列是真實類別，欄是判讀類別。計數零表示已測且沒有該類，NaN 表示缺測。

Labber 沿用 `data` 或 `counts` 通道及原先的數值軸。Tone sweep 的外軸在 Labber 仍叫 `Sweep Value`，Gain 用 a.u.，Freq 用 Hz。字串類別和讀錯機率表不加入 Labber 匯出。

## 舊檔處理

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。以下是 major 3 的歷史版面。缺 raw IQ 的 Rabi 檔仍拒讀。普通 T1 和固定 tone 的舊檔必須帶 [`docs/run_values` 的讀出類別](2026-12-27-t1-readout-classes.md)。拆分後的 Gain／Freq major 3 用舊數值軸還原固定的 g/e/Other 順序；其校正仍從該 Run 已保存的 cfg 讀取。歷史 Gain 可能有負值，新 Run 仍拒絕負增益端點。舊共用 tone sweep tag 不能確定外軸，仍不接受 Load。
