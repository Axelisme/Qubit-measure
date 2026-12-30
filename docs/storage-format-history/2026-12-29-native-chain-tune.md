**讀者：** operator、lab-author、framework-dev、agent。辨認讀出鏈調參的 Native 陣列及舊檔入口。

# 讀出鏈調參切換至 Native major 4

新 Run 的 `format` 仍為 `zcu.container`，`format_version` 改為 `4.0`。GUI 與腳本使用同一份 `RunSpec`。以下五個持久 tag 和 cfg 版號不變。

| Tag | cfg schema | `sums` 維度（NumPy 順序） | 座標的存檔單位 |
| --- | --- | --- | --- |
| `readout_tune_freq` | 4.0 | Frequency × Statistic | Frequency：Hz |
| `readout_tune_power` | 4.1 | Gain × Statistic | Gain：a.u.，保留正負號 |
| `readout_tune_length` | 4.1 | Length × Statistic | Length：µs，沿用舊單位 |
| `readout_tune_freq_gain` | 3.1 | Frequency × Gain × Statistic | Frequency：Hz；Gain：a.u. |
| `readout_tune_auto` | 3.0 | Search point × Statistic | `points`：`(MHz, a.u., us)` |

`/vars/sums` 保留 float64，未測格保留 NaN。`sums` 的 HDF5 屬性 `attrs.labels.Statistic` 依序列出區塊數、各讀出的 IQ 總和、各讀出的二階矩總和，以及按讀出對 `(i, j)` 字典序排列的 `Iᵢ Iⱼ`、`(Iᵢ Qⱼ + Qᵢ Iⱼ)/2` 和 `Qᵢ Qⱼ` 總和。名稱中的讀出號從 1 開始。Load 核對欄數和屬性中的完整欄序。早期的開發版把欄名另存成 `Statistic labels` dataset，見[讀出鏈欄名改存為屬性](2026-12-30-native-fixed-dimensions.md#讀出鏈欄名改存為屬性)。不加取數，不保存平均、分數或正規化參考值。選點仍使用[五發重複性分析](../../lib/zcu_tools/analysis/README.md#五發讀出調參)。

## Auto 的搜尋點與確認點

`readout_tune_auto` 的 `points` 是 `Search point × Parameter` 的 float64 矩陣。每列依序記頻率、帶正負號的 gain 與 ADC 窗長。三欄用同一個單位字串，存讀不換算。每列對應 `sums` 的一列及 `iterations` 的一個 int64 輪次。第 0 輪是粗看，同一輪可有多個點。

`coarse` 的 `Coarse column` 有 6 欄。`rounds` 用 `Round × Round column` 保存完成的輪次，每輪有 24 欄。這兩份紀錄在原計算單位下保存，[CoarseLook 和 SearchRound](../../lib/zcu_tools/analysis/readout_search.py) 說明欄位順序。

`confirm_point` 是沿 `Parameter` 的 float64 向量，三個值的順序和單位與 `points` 的一列相同。`confirm_sums` 沿 `Statistic` 保存獨立補量的總和，並帶同一份欄名屬性。沒有終點時兩者一起省略。在補量時停止則保留終點並將補量填滿 NaN。只存其中一份時拒讀。

## Labber 匯出與舊檔

四個掃描的 Labber 匯出仍用 `sums` 和數字統計索引。Auto 只在匯出時將 `points` 拆為 `point_freq`（Hz）、`point_gain`（a.u.）和 `point_length`（s），再附上 `iterations`。Labber 匯出不取代 Native 正本。

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。較早的開發版也用 `4.0`。若搜尋座標分存為 `point_freq`、`point_gain`、`point_length`，或確認點分存為 `confirm_freq`、`confirm_gain`、`confirm_length`，請保留原檔，用產生該檔的版本讀取。現行 Auto 不讀這兩種分欄格式。Auto 的舊欄位見[原格式紀錄](2026-12-17-readout-tune-auto.md)。

[回到歷程](INDEX.md)
