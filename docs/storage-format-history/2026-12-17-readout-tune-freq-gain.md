**讀者：** operator、lab-author、framework-dev、agent。辨識二維讀出調參的 Native 結果與 cfg。

# 讀出頻率與 gain 調參的存檔格式

[Readout frequency and gain tuning](../../zcu_lab/v2/chain/ro_optimize/freq_gain/core.py) 使用 tag `readout_tune_freq_gain`、`cfg_schema_version: 3.0`。cfg 包含 `qub_pulse`、`readout`、`freq`、`gain`、`reps`、`rounds`。

Native 變數 `sums` 是 float64 陣列，shape 為 `(freqs, gains, 56)`。最內軸 `Statistic` 是五讀區塊的 56 個 IQ 統計和，順序見 [`readout_tuning_sums`](../../lib/zcu_tools/analysis/readout_tuning.py)。這些和只累加完成輪；沒有取到資料的格是 NaN。每次 Run 共用的 IQ 正規化參考值不另存。座標是程式編譯後的實際值，`Gain` 保留正負號，以 a.u. 保存；`Frequency` 以 Hz 保存，載入後回到 MHz。

推出時沒有同 tag 的舊檔要遷移，既有的單軸讀出調參檔案也未改動。此後 cfg 的 gain 欄位改用[沒有 `step` 的等比掃描](2026-12-24-log-sweep.md)。新 Run 採 [Native major 4](2026-12-29-native-chain-tune.md)，以上的附軸舊檔仍可 Load。
