**讀者：** lab-author。查校準路線、分析與寫回。

# JPA 實驗

## JPA 校準 family（`jpa/`）

各 adapter 的 seed、裝置、單位、分析與 writeback 由 leaf guide 說明：

- [Freq](freq/guide.md)、[Flux](flux/guide.md)、[Power](power/guide.md)。
- [Auto optimize](auto_optimize/guide.md) 說明 search bounds、relative resolution 與總點數預算。
- [Flux onetone](flux_onetone/guide.md) 是 survey，不提出校準寫回。
- [Check](check/guide.md) 是 pump off/on 診斷，run 後 pump 保持 ON。

## 取數與存檔

Freq、Flux、Power 和 Auto optimize 用同批校正後的三階 IQ 統計量計算 g/e separation score。各準備分支以自身的實收發數正規化。結果保留分數，不另存 IQ 總和。Check 和 Flux onetone 保留複數平均 IQ，不增加逐發取數。

六個入口用 `RunSpec` 寫 Native major 4，也讀取符合原契約的 major 3。掃描座標不排序，缺測點留為 NaN。盤上欄位與 Labber 選集見[存檔格式歷程](../../../docs/storage-format-history/2026-12-29-jpa-native-named-arrays.md)。

### Auto optimize 存檔

五條通道共用 `Iteration` 座標。偏壓用裝置原生 a.u.，頻率存 Hz，功率存 dBm，phase 是整數索引。原本不符合單位契約的舊檔仍拒讀。

## JPA adapters

[實驗登錄](../../definitions.py)依校準順序排列。各 adapter 設定 `reps`、`rounds` 和 `relax_delay`，等待初值可改，不寫回校準。Freq、Flux、Power 和 Auto optimize 用一倍 T1。固定 capture 的選源和缺值處理見 [T1 時間尺度](../support/measure/README.md#其他表單初值)與 [`t1_initial_time`](../support/measure/ctx_helpers.py)。

純反射的 Flux onetone 等待 0.1 µs，Check 等待 0.5 µs。Auto optimize 的 sweep `expts` 提示如何分配解析度，flux 使用裝置原生值。

JPA Freq／Flux／Power／Check／OneToneFlux 的 run 配對 cfg／Result。前四個 primary 使用 explicit source 與本次 Plots，前三者只回傳最佳 scalar，Check 為空數值結果。Flux／Power 保留 GUI 圖軸重標政策與 best_jpa_* writeback，缺 cfg 也可離線分析。Auto optimize 以 RunRecord 傳遞逐次搜尋設定、phase 與分數，num_points 進 typed cfg。FIT 保留 phase 色彩與 neutral flux label，三個 best_jpa_* writeback 只取該來源的最佳 scalar。
