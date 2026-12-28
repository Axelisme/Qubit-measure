**讀者：** operator、lab-author、framework-dev、agent。辨認讀出鏈調參的 Native 陣列及舊檔入口。

# 讀出鏈調參切換至 Native major 4

新 Run 的 `format` 仍為 `zcu.container`，`format_version` 改為 `4.0`。GUI 與腳本使用同一份 `RunSpec`。以下五個持久 tag 和 cfg 版號不變。

| Tag | cfg schema | `sums` 維度（NumPy 順序） | 座標的存檔單位 |
| --- | --- | --- | --- |
| `readout_tune_freq` | 4.0 | Frequency × Statistic | Frequency：Hz |
| `readout_tune_power` | 4.1 | Gain × Statistic | Gain：a.u.，保留正負號 |
| `readout_tune_length` | 4.1 | Length × Statistic | Length：µs，沿用舊單位 |
| `readout_tune_freq_gain` | 3.1 | Frequency × Gain × Statistic | Frequency：Hz；Gain：a.u. |
| `readout_tune_auto` | 3.0 | Search point × Statistic | `point_freq`：Hz；`point_gain`：a.u.；`point_length`：s |

`/vars/sums` 保留 float64，未測格保留 NaN。`/vars/Statistic labels` 沿 `Statistic` 依序列出區塊數、各讀出的 IQ 總和、各讀出的二階矩總和，以及按讀出對 `(i, j)` 字典序排列的 `Iᵢ Iⱼ`、`(Iᵢ Qⱼ + Qᵢ Iⱼ)/2` 和 `Qᵢ Qⱼ` 總和。名稱中的讀出號從 1 開始。Load 核對完整欄序，不從寬度猜順序。不加取數，不保存平均、分數或正規化參考值。選點仍使用[五發重複性分析](../../lib/zcu_tools/analysis/README.md#五發讀出調參)。

Auto 的 `iterations` 沿 `Search point` 保存 int64；0 是粗看。`coarse` 的 `Coarse column` 有 6 欄；`rounds` 用 `Round × Round column` 保存完成的輪次，每輪有 24 欄。這兩份紀錄在原計算單位下保存，[CoarseLook 和 SearchRound](../../lib/zcu_tools/analysis/readout_search.py) 說明欄位順序。`confirm_freq`、`confirm_gain` 和 `confirm_length` 各存成純量，單位同搜尋座標；`confirm_sums` 共用 `Statistic`。沒有終點時四者一起省略；在補量時停止則保留座標並將補量填滿 NaN。四者只保存一部分時拒讀。

四個掃描的 Labber 匯出仍用 `sums` 和數字統計索引。Auto 仍只匯出 `point_freq`、`point_gain`、`point_length` 和 `iterations`。Labber 匯出不取代 Native 正本。

Native major 3 的欄位與附軸解析不變。每個 `RunSpec.native_v3` 繼續還原該 tag 原先支援的舊檔；不轉檔、不改原始檔。Auto 的舊欄位見[原格式紀錄](2026-12-17-readout-tune-auto.md)。

[回到歷程](INDEX.md)
