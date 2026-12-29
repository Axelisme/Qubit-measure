# 單發校準與檢查：Native major 4

**讀者：** operator、lab-author。核對校準 Run 的欄位，以及舊檔的讀取限制。

新 Run 使用 `zcu.container` 4.0。五個持久 tag 與 `cfg_schema_version` 4.0 不變。各份量測和掃描座標是 `/vars/<name>` 的獨立 dataset，按 NumPy 順序標明 `dims`。cfg 仍保留在 `/docs/cfg`，Analysis／Post-Analysis 摘要不變。

| Tag | 量測陣列與順序 | 座標與單位 |
| --- | --- | --- |
| `singleshot/ge` | `Signal`：`(Prepared State, Shot Index)`，complex128 IQ，a.u. | `Prepared State` 的 0、1 是 probe off、on；`Shot Index` 從 0 起。兩軸無單位。 |
| `singleshot/check` | `Signal`：`(shot,)`，complex128 IQ，a.u. | `shot` 從 0 起，Labber 匯出時單位是 `point`。Analyze 從同次 Run 的 cfg 取得 circle 校準。 |
| `singleshot/qutrit_population` | `Signal`：`(Prepared State, Shot Index)`，complex128 IQ，a.u. | `Prepared State` 的 0、1、2 是 g、e、f 的準備順序；`Shot Index` 從 0 起。兩軸無單位。 |
| `singleshot/ac_stark` | `Class counts`：`(Stark Pulse Gain, Frequency, Class counts.Readout class)`，float64，count | Gain 存 a.u.；頻率存 Hz，Load 還原為 MHz。 |
| `singleshot/reset_check` | `Class counts`：`(Gain, Reset State, Class counts.Readout class)`，float64，count | Gain 存 a.u.；`Reset State` 的 0、1、2 依序表示 reset 前、只做 reset、reset 後再做 Rabi，無單位。 |

`Prepared State`、`Reset State`、`Shot Index` 和 `shot` [不另存座標](2026-12-30-native-fixed-dimensions.md#固定座標不再另存)，前兩者以標籤屬性保存順序。

Raw IQ 不縮減為發數。Raw IQ 和 counts 中的 NaN 留在原來的缺測位置，不以零補值。`Class counts.Readout class` 保存當次欄序；`Class counts.Readout class.Confusion matrix` 的列是真實類別、欄是判讀類別，沒有校準表時省略。Labber 保留原有 raw IQ 或 counts 匯出，不加入字串標籤或校準表。Coherence fluxdep 的 `singleshot-ge.h5` 和一般 GE Run 使用同一格式。

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。缺 `readout_classes` 的舊 AC Stark 和 Reset check Run 仍拒讀，因為無法從欄數判斷第三類。舊格式的離線讀取方法見 [AC Stark 和 Reset check 保存讀出類別](2026-12-27-ac-stark-reset-check-readout-classes.md)。
