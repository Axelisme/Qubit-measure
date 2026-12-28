# 脈衝長度 Rabi 讀出鏈

**讀者：** operator、lab-author。判斷同名長度 Rabi 讀出鏈檔案能否載入。

`chain/len_rabi` 的 `cfg_schema_version` 是 `2.0`。新版的 `Length` 軸保存硬體實際的總脈衝長度（秒），包含 flat_top 的上升與下降沿。每點保存 49 個讀出鏈統計總和 `sums`，以及 `block_counts` 和 `pair_counts`，不存個別 IQ。沒有 cfg 仍可分析；寫回只提出不需要原始脈衝的 Rabi 頻率。

[退役的同名實驗](2026-12-03-readout-chain-removal.md) 的 cfg 版本是 `1.0`，保存的是 cycle 特徵統計。舊檔缺新版必填的 `sums`、`block_counts` 和 `pair_counts`。Load 指出缺少這些變數並拒絕載入，不轉換舊檔。

此頁記錄 Native major 3 的格式。新檔見[讀出鏈時域的 Native major 4 格式](2026-12-29-native-chain-time.md)。
