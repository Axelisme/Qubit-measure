# X180 T1 讀出鏈

**讀者：** operator、lab-author、framework-dev、agent。辨識 X180 T1 讀出鏈的存檔與可還原的資料。

`chain/x180_t1` 的 `cfg_schema_version` 從 `2.0` 開始，與同批脈衝讀出鏈實驗一致。這是新 tag，不是 [2026-12-03 退役的 `chain/t1`](2026-12-03-readout-chain-removal.md)，不轉換舊資料。

每點保存硬體取整後的等待時間、49 個讀出鏈統計總和 `sums`，以及兩種計數 `block_counts`、`pair_counts`。不存個別 IQ。等待使用等距掃描或查表掃描；Load 不用 cfg 重建等待軸。只要結果資料有效，缺 cfg 也能分析。

此頁記錄 Native major 3 的格式。新檔見[讀出鏈時域的 Native major 4 格式](2026-12-29-native-chain-time.md)。
