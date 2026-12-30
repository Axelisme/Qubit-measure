# 脈衝 Ramsey 讀出鏈

**讀者：** operator、lab-author、framework-dev、agent。辨識同名的新舊 Ramsey 讀出鏈檔案。

`chain/t2ramsey` 的 `cfg_schema_version` 是 `2.0`。當時的 major 3 格式每點保存實際等待、49 個讀出鏈統計總和 `sums`，以及 `block_counts` 和 `pair_counts`。不存逐發 IQ。`docs/run_values` 的 `true_activate_detune` 以 Hz 保存硬體取整後的相位斜坡，未知時省略。缺 cfg 或斜坡時仍可分析 T2* 和條紋頻率，但不提出 qubit 頻率寫回。

[退役的同名實驗](2026-12-03-readout-chain-removal.md)使用 `cfg_schema_version: 1.0`，保存 `cycle_count`、`feature_sums` 和 `product_sum`。Load 會指出缺少新版必填的 `block_counts`、`pair_counts` 和 `sums`，不修改、不轉換舊檔。需要解讀舊檔時，用退役前的 `f38c8a925` 離線讀取。

此頁記錄 Native major 3 的格式。新檔見[讀出鏈時域的 Native major 4 格式](2026-12-29-native-chain-time.md)。
