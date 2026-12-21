**讀者：** lab-author。查校準路線、分析與寫回。

# JPA 實驗

## JPA 校準 family（`jpa/`）

各 adapter 的 seed、裝置、單位、分析與 writeback 由 leaf guide 說明：

- [Freq](freq/guide.md)、[Flux](flux/guide.md)、[Power](power/guide.md)。
- [Auto optimize](auto_optimize/guide.md) 說明 search bounds、relative resolution 與總點數預算。
- [Flux onetone](flux_onetone/guide.md) 是 survey，不提出校準寫回。
- [Check](check/guide.md) 是 pump off/on 診斷，run 後 pump 保持 ON。

## JPA adapters

[實驗登錄](../../definitions.py)依校準順序列出這六個入口。各 adapter 設定 `reps`、`rounds` 和 `relax_delay`，等待初值可改，不寫回校準。Freq、Flux、Power 和 Auto optimize 用一倍 T1。它們透過 [`t1_initial_time`](../support/measure/ctx_helpers.py) 讀固定 capture，保留來源名稱或 alias。Form 對 `Expr("<倍率> * <來源路徑>")` 求值，`seed_sources` 記下 expression 和 available 狀態。缺 T1 用 30 µs，值無效時留空，讀取失敗則傳回原錯誤。

純反射的 Flux onetone 等待 0.1 µs，Check 等待 0.5 µs。Auto optimize 的 sweep `expts` 提示如何分配解析度，flux 使用裝置原生值。

JPA Freq／Flux／Power／Check／OneToneFlux 的 run 配對 cfg／Result。前四個 primary 使用 explicit source 與本次 Plots，前三者只回傳最佳 scalar，Check 為空數值結果。Flux／Power 保留 GUI 圖軸重標政策與 best_jpa_* writeback，缺 cfg 也可離線分析。AutoOptimize 也以 RunRecord 傳遞 grouped 結果，num_points 進 typed cfg；FIT 保留 phase 色彩與 neutral flux label，三個 best_jpa_* writeback 只取該來源的最佳 scalar。
