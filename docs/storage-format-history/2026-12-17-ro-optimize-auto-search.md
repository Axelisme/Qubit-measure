**讀者：** operator、lab-author、framework-dev、agent。辨識一般讀出 Auto Optimize 的兩版結果，並選擇讀取方式。

# 一般讀出 Auto Optimize：搜尋紀錄與獨立補量

`twotone/ro_optimize/auto` 改用共用搜尋。Native tag 仍是 `twotone/ge/ro_optimize/auto`，`cfg_schema_version` 從 `3.0` 升為 `4.0`。cfg 用連續範圍、初始設定、κ、Reps、輪數上限與確認次數，不再用候選數、種子、Rounds 或 skew penalty。

本頁記錄當時的 Native major 3 格式。新 Run 見[讀出最佳化的 Native major 4 格式](2026-12-29-twotone-ro-optimization-native-v4.md)。

## Major 3 保存什麼

| Native 變數 | 內容 |
| --- | --- |
| `point_freq`、`point_gain`、`point_length`、`iterations` | 各搜尋點的頻率（Hz）、signed gain（a.u.）、ADC 窗（秒）與輪次（0 是粗看）。 |
| `ge_sums` | `(點數, 2, 10)`，各點 g、e 的三階 IQ 和。 |
| `confirm_freq`、`confirm_gain`、`confirm_length` | 終點的頻率（Hz）、帶正負號的 gain（a.u.）與 ADC 窗長（s），各存成 scalar。 |
| `confirm_ge_sums` | 獨立補量的 `(2, 10)` IQ 和。無終點就省略這四個變數；補量時停止則保留座標，和填 NaN。座標或和缺少一部分時拒絕讀入。 |
| `coarse`、`rounds` | 粗看決定及已完成的輪次紀錄。停止時保留已量完整的長度，未完成的輪次沒有模型紀錄。 |

Analyze 從 Native IQ 和計算 SNR，從保存的紀錄畫圖，不重跑搜尋。Labber 只匯出搜尋點的三個座標與輪次，沒有 SNR；要重算分數、看補量或還原搜尋圖，請保留 Native `data.h5`。

## 舊檔怎麼讀

現行 Load 拒絕 3.0 舊檔，列出缺少的變數並指向本索引。舊檔的 `readout_freq`、`readout_gain`、`readout_length` 和 `snr` 無法還原新搜尋的 IQ 和、輪次模型與補量。用 `f32142c2e` 的 checkout 離線讀取舊檔，不覆寫原檔。判讀舊 `readout_length` 時，先確認是 [ADC 窗變更](2026-12-17-readout-auto-length.md)前的 RF 長度，還是變更後的 ADC 窗長。

歷史 Labber 匯入遇到舊 auto 檔只列為 pending，不轉成 Native Run；保留原始 Labber 資料。不要用新格式的欄位補造量測資料。
