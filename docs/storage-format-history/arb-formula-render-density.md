# Arb formula recipe 渲染密度

**讀者：** lab-author、framework-dev。辨識 formula recipe 的渲染密度欄位與版本相容性。

2026-12-02 起，arb 波形 `.npz` 的 `recipe_json` 可以包含 `render_samples_per_us`。此欄位是有限正數，單位是每 µs 的樣本數。不接受布林值或字串。

渲染產生 `round(總時長 µs × 密度) + 1` 個樣本，包含起點與終點。樣本數不得超過 `MAX_ARB_WAVEFORM_SAMPLES`（1,000,001）。建立、預覽與重算都採用 recipe 的密度。播放仍使用已存的樣本，不由 recipe 重算。

省略此欄位時仍以每 µs 1000 點渲染，序列化不補寫。既有 recipe 不需要遷移。此變更不增加版本欄位，也不改 NPZ 的外層欄位。舊版 recipe reader 不認得 `render_samples_per_us`，會拒絕含此欄位的資產。

讀寫入口與其他限制見 [formula recipe 約束](../../lib/zcu_tools/resources/waveform_assets.md#資產與-recipe-約束)。
