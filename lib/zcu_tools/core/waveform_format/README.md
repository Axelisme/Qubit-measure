**讀者：** framework-dev。從 samples 編碼 NPZ，或辨識 decode 的錯誤。

# `zcu_tools.core.waveform_format`

[公開介面](__init__.py)只收值或 bytes，不接檔案路徑，也不管理資產版本。

- `validate_samples` 驗證 time、I 和 Q，回傳本次建立的 `WaveformSamples`；精確的單位、長度和幅度限制見其 docstring。`peak_abs` 和 `hash_samples` 使用 reference samples。
- `decode_npz` 與 `encode_npz` 讀寫 `WaveformFile`。查 docstring 的 NPZ keys、無 Q 的表示，以及 `recipe_json` 的驗證。Codec 不執行 pickle 或公式。
- 失敗拋 `WaveformFormatError`，使用 `reason` 與 typed `data` 指出原因。檔案 owner `resources` 在接縫轉譯成 `ArbWaveformError`。

[波形資產規格〈資產與 recipe 約束〉](../../resources/waveform_assets.md#資產與-recipe-約束)說明 codec 驗證、實體 I/O、公式和播放的分工。核心與資產的依賴邊界見 [ADR-0072〈共享核心 core 與 cfg_model〉](../../../../docs/adr/0072-module-boundaries.md#共享核心-core-與-cfg_model)。
