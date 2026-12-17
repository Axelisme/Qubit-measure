**讀者：** operator、lab-author、framework-dev、agent。判讀自動讀出搜尋檔案中的長度。

# 自動讀出搜尋的長度改為 ADC 窗

`ro_optimize/auto` 的每個候選現在用 `readout_length` 設定 ADC 窗。RF 脈衝長度跟著增減，維持原讀出模組的脈衝減窗長度差。改動前，同一欄記的是 RF 脈衝長度，ADC 窗不隨候選改變。

Tag `twotone/ge/ro_optimize/auto`、`cfg_schema_version: 3.0`、變數名、軸和單位都不變。`readout_length` 仍以秒保存，讀取後仍以 µs 表示。

**3.0 的讀取行為。** 當時的讀取端仍還原 cfg 和結果，不區分變更前後的檔案，也不換算長度。Analyze 和寫回把欄值當成讀出窗長，因此變更前檔案的提案可能不同於當時實際量測的窗長。現行版本已[改存搜尋紀錄與補量結果](2026-12-17-ro-optimize-auto-search.md)，不再讀取 3.0 檔。

**依據。** 使用者 2026-12-17 裁定，只適用於這次自動讀出搜尋的長度變更。
