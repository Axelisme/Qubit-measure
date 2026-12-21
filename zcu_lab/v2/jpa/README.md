**讀者：** lab-author。查校準路線、分析與寫回。

# JPA 實驗

## JPA 校準 family（`jpa/`）

各 adapter 的 seed、裝置、單位、分析與 writeback 由 leaf guide 說明：

- [Freq](freq/guide.md)、[Flux](flux/guide.md)、[Power](power/guide.md)。
- [Auto optimize](auto_optimize/guide.md) 說明 search bounds、relative resolution 與總點數預算。
- [Flux onetone](flux_onetone/guide.md) 是 survey，不提出校準寫回。
- [Check](check/guide.md) 是 pump off/on 診斷，run 後 pump 保持 ON。

## Auto optimize 存檔

`jpa/auto_optimize` 保存 `jpa_flux`、`jpa_freq`、`jpa_power`、`jpa_phase` 和 `snr`。`jpa_phase` 是整數索引。`jpa_flux` 保存裝置原生值，單位為 a.u.，不縮放。嚴格載入時拒絕單位為 A 的舊 grouped 變數。

## JPA adapters

[實驗登錄](../../definitions.py)依校準順序排列。各 adapter 設定 `reps`、`rounds` 和 `relax_delay`，等待初值可改，不寫回校準。Freq、Flux、Power 和 Auto optimize 用一倍 T1。固定 capture 的選源和缺值處理見 [T1 時間尺度](../support/measure/README.md#其他表單初值)與 [`t1_initial_time`](../support/measure/ctx_helpers.py)。

純反射的 Flux onetone 等待 0.1 µs，Check 等待 0.5 µs。Auto optimize 的 sweep `expts` 提示如何分配解析度，flux 使用裝置原生值。

JPA Freq／Flux／Power／Check／OneToneFlux 的 run 配對 cfg／Result。前四個 primary 使用 explicit source 與本次 Plots，前三者只回傳最佳 scalar，Check 為空數值結果。Flux／Power 保留 GUI 圖軸重標政策與 best_jpa_* writeback，缺 cfg 也可離線分析。AutoOptimize 也以 RunRecord 傳遞 grouped 結果，num_points 進 typed cfg；FIT 保留 phase 色彩與 neutral flux label，三個 best_jpa_* writeback 只取該來源的最佳 scalar。
