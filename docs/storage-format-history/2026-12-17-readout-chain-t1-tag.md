**讀者：** operator、lab-author、framework-dev、agent。辨認同名的兩代 `chain/t1` 檔案，以及前一個 tag。

# T1 讀出鏈的 tag 改為 `chain/t1`

`e5d2444fae` 把 New Tab 的 T1 讀出鏈移到 `chain/t1`，並以同名 tag 存檔。MCP recipe 仍叫 `readout_chain_t1`。這次只改 tag，`cfg_schema_version` 仍是 4.0。每個等待點仍保存 `sums` 的 49 個正規化統計量總和，以及 `block_counts` 和 `pair_counts`。不保存逐發 IQ。

前一版 tag `readout_chain_t1` 沒有檔案需要遷移。新版不接受這個 tag，不加別名，不重寫舊檔。

2026-12-03 退役的 `chain/t1` 也使用同名 tag，但 `cfg_schema_version` 是 1.0。它保存 `cycle_count`、`feature_sums` 和 `product_sum`，缺少新版必填的 `block_counts`、`pair_counts` 和 `sums`。Load 因缺少必填變數而在解讀數據前拒絕。需要讀取退役檔時，依[退役紀錄](2026-12-03-readout-chain-removal.md)取回舊版，離線開啟，不改原檔。
