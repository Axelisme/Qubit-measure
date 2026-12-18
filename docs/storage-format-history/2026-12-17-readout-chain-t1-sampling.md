**讀者：** operator、lab-author、framework-dev、agent。確認 T1 讀出鏈新增取樣欄位後的存檔與載入方式。

# T1 讀出鏈 cfg 4.1：取樣方式

Native tag 仍為 `chain/t1`。`docs/cfg` 新增 `values.sampling`，值為 `linear` 或 `decay`。兩種模式都寫 `cfg_schema_version: 4.1`。舊欄位沒有改名或移除，舊 cfg 仍可還原，所以只升 minor。變數 `sums`、`block_counts`、`pair_counts` 不變；Delay 軸仍以秒保存實際量化等待，不依 cfg 重建。

舊的 `chain/t1` 4.0 檔案不必轉換。缺少 `sampling` 時還原為 `linear`，因為舊版只支援線性掃描。4.0 的 reader 忽略新欄位，仍能依保存的實際 Delay 軸分析，但無法重現 `decay` 的 cfg。Analyze 不要求 cfg。其他 tag 與退役資料仍按 [T1 讀出鏈的 tag 紀錄](2026-12-17-readout-chain-t1-tag.md)處理。
