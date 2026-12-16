**讀者：** framework-dev。從 samples 編碼 NPZ，或辨識 decode 的錯誤。

# `zcu_tools.core.waveform_format`

[公開介面](__init__.py)只收值或 bytes，不接檔案路徑。

- `validate_samples` 驗證 time、I 和 Q，回傳本次建立的 `WaveformSamples`；精確的單位、長度和幅度限制見其 docstring。`peak_abs` 和 `hash_samples` 使用 reference samples。
- `decode_npz` 與 `encode_npz` 讀寫 `WaveformFile`。查 docstring 的 NPZ keys、無 Q 的表示，以及 `recipe_json` 的驗證。Codec 不執行 pickle 或公式。
- 失敗拋 `WaveformFormatError`，使用 `reason` 與 typed `data` 指出原因。檔案 owner `resources` 在接縫轉譯成 `ArbWaveformError`。

[波形資產規格](../../resources/waveform_assets.md)說明公式、路徑和 I/O。[ADR-0072〈共享核心 core 與 cfg_model〉](../../../../docs/adr/0072-module-boundaries.md#共享核心-core-與-cfg_model)與 [ADR-0063〈設定快照與 acquired 事實〉](../../../../docs/adr/0063-persistence-ownership.md#設定快照與-acquired-事實)說明編解碼、資產和播放的分工。
