**讀者：** operator、lab-author、framework-dev、agent。辨識同名的新舊 echo 讀出鏈檔案。

# 脈衝 echo 讀出鏈

`chain/t2echo` 的 `cfg_schema_version` 是 `2.0`。新版每點保存實際總等待、49 個統計總和 `sums`、`block_counts` 和 `pair_counts`，不存逐發 IQ。`docs/run_values` 的 `true_activate_detune` 以 Hz 保存硬體取整後的相位斜坡，未知時省略。Analyze 可以不還原 cfg，但斜坡未知時回報輸入錯誤，不用名目設定替代。

[退役的同名實驗](2026-12-03-readout-chain-removal.md)使用 `cfg_schema_version: 1.0`，保存 `cycle_count`、`feature_sums` 和 `product_sum`。Load 會指出缺少新版必填的 `block_counts`、`pair_counts` 和 `sums`。不修改、不轉換原檔。需要解讀舊檔時，用退役前的 `f38c8a925` 離線讀取。

新版定義見 [echo 讀出鏈的 AXES_SPEC](../../zcu_lab/v2/chain/t2echo/core.py)。
