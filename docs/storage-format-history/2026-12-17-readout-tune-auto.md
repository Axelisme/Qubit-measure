**讀者：** operator、lab-author、framework-dev、agent。查讀出鏈自動調參的 Native、Labber 變數與停止時的保存方式。

# Readout auto tuning 的搜尋紀錄

本頁記錄 `chain/ro_optimize/auto` 初次推出時的 Native major 3 格式。新 Run 見[讀出鏈調參的 Native major 4 格式](2026-12-29-native-chain-tune.md)。Tag `readout_tune_auto` 與 cfg schema 3.0 不變，舊檔仍可 Load。

| Native 變數 | 內容 |
| --- | --- |
| `point_freq`、`point_gain`、`point_length` | 每個搜尋點的頻率（Hz）、帶正負號的 gain（a.u.）、ADC 窗長（s）。 |
| `iterations` | 每個搜尋點所屬的輪次；0 是粗看。 |
| `sums` | 每點 56 個正規化 IQ 統計和；順序見 [五發讀出的統計](../../lib/zcu_tools/analysis/readout_tuning.py)。 |
| `coarse`、`rounds` | 粗看的一列判斷（6 欄），及每個完成輪次的一列紀錄（24 欄）。欄位見 [CoarseLook 與 SearchRound](../../lib/zcu_tools/analysis/readout_search.py)。粗看未完成時，其紀錄填 NaN。 |
| `confirm_freq`、`confirm_gain`、`confirm_length` | 終點的頻率（Hz）、帶正負號的 gain（a.u.）與 ADC 窗長（s），各存成 scalar。 |
| `confirm_sums` | 補量的 56 個和。沒有終點時省略這四個變數；補量中停止時保留終點座標，和填 NaN。座標或和缺少一部分時拒絕讀入。 |

停止時只保留已完整量完的長度程式。重新分析直接使用存下的判斷與統計和，不重跑搜尋。檔案不另保存分數或正規化的中心與尺度。

Labber 只匯出前三個座標變數與 `iterations`。用於重新分析的統計和與紀錄留在 Native 檔。
