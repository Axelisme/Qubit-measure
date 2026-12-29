# Twotone 讀出最佳化改用 Native major 4

**讀者：** operator、lab-author。查六個讀出最佳化實驗的新陣列、舊檔讀法及 Labber 通道。

新檔用 `format_version="4.0"`，各陣列直接存為 `/vars/<name>` dataset。下表的維度依 NumPy 順序。具名統計量的 `Moment` 座標由宣告產生；同一欄位使用相同的前綴，例如 `IQ sums.Moment`。實驗 tag 和 cfg 版本不變。

| Tag | `cfg_schema_version` | Native 量測陣列與維度 | Labber 通道 |
| --- | --- | --- | --- |
| `twotone/ge/ro_optimize/freq` | `3.0` | `IQ sums`：`Prepared State`, `Frequency`, `IQ sums.Moment`。`Frequency` 存 Hz。 | `data`，`Frequency` |
| `twotone/ge/ro_optimize/freq_gain` | `3.0` | `IQ sums`：`Prepared State`, `Frequency`, `Gain`, `IQ sums.Moment`。`Frequency` 存 Hz，`Gain` 存 a.u.。獨立校準也用這份宣告。 | `data`，`Frequency` × `Gain` |
| `twotone/ge/ro_optimize/length` | `3.1` | `IQ sums`：`Readout Length`, `Prepared State`, `IQ sums.Moment`。`Readout Length` 存 s，只累加完整掃描。 | `data`，`Readout Length` |
| `twotone/ro_optimize/power_qnd` | `2.0` | `IQ sums`：`Gain`, `Branch`, `IQ sums.Moment`, `IQ sums.Moment`。後兩軸依序是 R1、R2。 | `sums`，`Gain` × `Branch` × `R1 features` × `R2 features` |
| `twotone/ge/ro_optimize/auto` | `4.0` | `point_freq`（Hz）、`point_gain`（a.u.）、`point_length`（s）、`iterations` 沿 `Search point`。`IQ sums` 另有 `Prepared State` 和 `IQ sums.Moment`。`coarse`、`rounds` 保存決策紀錄。 | 依序 `point_freq`、`point_gain`、`point_length`、`iterations` |
| `twotone/ge/ro_optimize/weights` | `3.0` | `Signal`：`Prepared State`, `Time`，兩條未扣 ADC 零點的平均 IQ。`Prepared State` 依序是 π off、on，以標籤 g、e 保存，[不另存座標](2026-12-30-native-fixed-dimensions.md#固定座標不再另存)。`Time` 存 s。 | `data`，`Prepared State` × `Time` |

Freq、FreqGain 和 Length 用校正後的三階總和與純量 `Skew penalty` 重算 SNR，不另存分數。這三個實驗的舊 Native `data` 只有 SNR。只有分數的 Result 存為 major 4 時寫 `Signal` 而非補出 `IQ sums` 或 `Skew penalty`。三階矩依每個準備方式的實收發數正規化，準備順序是 g 後 e。未知點仍為 NaN。

Power QND 的分支索引是 `4 * prepare_pi + 2 * r1_on + middle_pi`。`IQ sums[..., 1, 2]` 是同一發扣零點後 `I_R1 × Q_R2` 的總和，不是把兩份邊際總和相乘。Native 以欄名保存特徵順序，Labber 仍以數字索引。Auto 在 `confirm_freq`、`confirm_gain`、`confirm_length` 保存已選終點，並在 `Confirmation IQ sums` 保存獨立補量；未選終點時沒有這四份陣列，已選但未完成補量時總和為 NaN。

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。Auto 的較早格式與 Power QND 的不支援版本仍按各自歷史條目的方式讀取。舊 cfg 能否還原仍依該入口原有 cfg 規則判定。
