# T1 讀出鏈與讀出調參的存檔格式

**讀者：** operator、lab-author、framework-dev、agent。辨識 `readout_chain_t1` 與 `readout_tune_*` 的存檔，查各變數的意義與版面。

2026-12-06 的兩類實驗只存跨 cycle 或跨塊累加的總和，不存單發 IQ。當時的總和沿用儀器的 IQ 單位；後續見[讀出鏈的 IQ 正規化](2026-12-13-readout-normalization.md)。兩者都是新實驗，2026-12-06 隨讀出鏈重做合併到 main（`456515286`），沒有舊檔要遷移。它們和 2026-12-03 退役的舊讀出鏈實驗是不同實驗，舊檔見[舊讀出鏈實驗退役](2026-12-03-readout-chain-removal.md)。

## T1 讀出鏈

- Tag `readout_chain_t1`，`cfg_schema_version` 3.0，Labber 版面 `independent`。
- `n90_sums`：float64，軸為 N90 statistic（0–89）與 Delay（存為 s）。每個等待點一列 90 個總和。
- `cycle_counts`：int64，軸為同一個 Delay，記每點完成的 cycle 數。
- 沒量到的點 cycle 數為 0、總和為 NaN。總和除以 cycle 數得到各統計量的平均。
- 在 `480c1e279`，`_n90_polynomials.json` 定義 90 個統計量的順序與多項式，`readout_chain_stats.N90_POLYNOMIALS` 載入這個定義。
- 3.0 的每個 cycle 重複八次 `wait τ → read → read`。每發讀出後用 `delay_auto()` 等 ADC 視窗結束，現行版的時序見 [guide](../../zcu_lab/v2/chain/t1/guide.md#sequence-and-key-settings)。

後續格式見[存檔歷程的 49 維條目](INDEX.md#readout-chain-t1-stats49)。

## 讀出調參

以下是初版的附軸格式。新檔見[讀出鏈調參的 Native major 4 格式](2026-12-29-native-chain-tune.md)。

- Tag 分別是 `readout_tune_power`、`readout_tune_length`、`readout_tune_freq`，`cfg_schema_version` 都是 3.0。
- 唯一變數 `sums`：float64，軸為 Statistic（0–55）與掃描軸：Gain（a.u.）、Length（µs，ADC 積分窗）或 Frequency（存為 Hz）。
- 每格 56 個數依序是：塊數；五發各自的 I、Q 和；五發各自的 I²、IQ、Q² 和；十對發（i < j，字典序）各自的 I_i·I_j、(I_i·Q_j + Q_i·I_j)/2、Q_i·Q_j 和。順序由 [`readout_tuning_sums`](../../lib/zcu_tools/analysis/readout_tuning.py) 定義。
- 沒量到的格整列為 NaN。跨輪的總和直接相加。
- 這 56 個數只到二階矩：可重算 r²、λ、R 與選點，推不出它們的抽樣誤差。
