# T1 讀出鏈樣本紀錄改存標準誤

**讀者：** operator、lab-author、framework-dev、agent。查 T1 樣本的欄位，並在分析時辨識標準誤大於估計值的新樣本。

新寫入的 `readout_chain_t1` 樣本以 µs 保存估計值 `t1_us` 與一個標準誤 `t1_err_us`，不寫 `t1_upper95_us`。舊紀錄保留原欄位，不重寫。這項變更取代[前一版樣本格式](2026-12-12-readout-chain-t1-sample-upper-limit.md)。

若不採用掃描無法解析的新點，篩掉 `t1_err_us > t1_us` 的列。Run 的 `cfg_schema_version: 4.0` 與[統計量](2026-12-12-readout-chain-t1-stats49.md)不變，原有 4.0 檔照常載入。

**依據。** 使用者 2026-12-17 裁定，採用標準誤作為 T1 樣本的誤差。
