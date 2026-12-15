---
date: 2026-11-14
status: active
superseded_by: null
related:
  - docs/adr/0078-evolution-module-boundary.md
  - lib/zcu_tools/simulate/evolution/README.md
  - docs/discussions/2026-11-16-floquet-kept-price.md
basis:
  repo_commit: 91e3c54a4
  external_sources: none
---

# Single-tone RWA 以 endpoint kick 保留，guard 改用 κ₂

## 結論

2026-11-14，使用者在簡化實作和保留速度優勢之間，選擇保留 `single_tone_rwa` 並用一階 endpoint kick 修正，也選擇在落地前不先把它移出預設選路。落地做法是在每列演化前後各 kick 一次，丟棄初始 kick 後小於 `1e-5` 的跨 component density 項。最後放行改用省略邊係數的譜範數指標 κ₂，上限 `0.08`，取代剩餘 population transfer 比較；根據 population 把邊加回的步驟仍保留。

當時延期的是**調價工作**，不是 kick 有某種延後成本。當時在 plateau 的預設候選中，RWA 仍排在 `floquet_period` 之前，兩者不比價。脈衝長度掃描 L 和雙 gate 間的 idle 掃描 I，在當時 warm 對照中，kick 版 RWA 慢 16–48%，超過 10% 的原判準。審閱接受該交付缺口，但未放寬判準。

## 為什麼不能只收 guard

使用者 11-13 問：「我想知道的是，他的優勢來源是不用重建頻率，那誤差來源呢？能縮小嗎？」調查遂從刪除或收窄 guard 轉為先查誤差再試修正。舊 guard 在 221 個真實模型點放行 20 個超標點；完整 density 最大絕對誤差 `1.08e-2`，標準為 `2e-3`。N 型序列改成隨機相位後，21 點有 15 點超標，最大 `1.07e-2`。原 X、Y、−X、−Y 循環會抵消部分一階誤差，因此沒顯出這個問題。

省略快速項讓相干元素留下一階誤差，量級約為耦合除以失諧；guard 用的 population transfer 代理量卻隨這個比值的平方變化。脈衝終點相位也會改變誤差，整數失諧週期不能代表附近時長。試過多指標和貼近樣本邊界的收窄，都不能給出跨 gate 累積誤差的界；單用 transfer `T ≤ 1e-4` 仍全放行上述 21 點。按低能階單列指標只在必要時 kick，沒有顧到高能階和序列相位，在相同序列等同沒修。只把靜態邊加回也受 phase、pruning 和 retained dimension 限制，沒救回四組 workload。這些失敗不表示頭尾修正無效。

## 速度取捨

研究用 F（載波掃描）、L、I、N（相位循環 gate 數）各 24 點。非獨占對照讓四組都走 `floquet_period`，總量級約 340 ms；若每組各走較快且合格的路徑，估計合計約 144 ms，假設 L、I 選 `floquet_period`，不是落地預設的實測加速比。只做全 kick、不丟跨 component 小項時精度改善，但 L 和 I 各約為 `floquet_period` 的 1.9、3.6 倍。丟項容差 `1e-4` 雖省時間，卻在 200 gates 隨機相位序列測得累積誤差 `7.3e-4`，因此選更嚴的 `1e-5`，並要求重驗長序列；該誤差不是任意序列上界。

Kick 價格、一次 evolve 內重用 `floquet_period` 週期與量表 benchmark 留待下個 effort，沿用原判準。重用候選在 N 的 `warm_clear_history` 成對對照中，wall 比值中位數 `1.079873` 超過不得變慢的 1；成因當時未定，候選未收。[雙音 Floquet／DOP853 調價討論](2026-11-16-floquet-kept-price.md) 的兩 family 校準是另一項交付，不算本案延期的價格工作。

## 怎樣查放行，以及驗收在哪裡

此案交付 `single_tone_rwa_diagnostic`、`SingleToneRWADiagnostic`、`RWAGuardMetric` 與 `RWAUncomputed`。使用者 11-14 一併追認低或零 carrier 是有效查詢的拒收，不是非法輸入。沒算的後續指標不作零，也不為診斷補算；契約外輸入仍失敗。`kappa2` 取代 `omission_transfer`，不留別名。唯讀查詢不改演化、選路或 history。現行欄位、單位和失敗條件見 [Evolution README〈Constant RWA guard diagnostics〉](../../lib/zcu_tools/simulate/evolution/README.md#constant-rwa-guard-diagnostics)。

## 依據

截至 11-17 的落地與測試修正、當時文件見 `91e3c54a4`。落地前的新 guard 驗收中，放行點的完整 density 最大絕對差都不超過 `2e-3`。恢復的 12 個舊 gain-sweep 輸入對獨立參考最大誤差 `6.480447e-4`；κ₂ 邊緣內側案例為 `3.061429e-13`。這些是不同驗收集合，本文沒有保留 200-gate 改用 `1e-5` 的獨立重驗數字；固定集合的餘裕不證明 `0.08` 是最大可用門檻，也不證明任意序列合格。一次性研究與驗收工作檔未入庫，本文沒有記各時間對照的精確 checkout 或重複次數。

[Gain-sweep 契約](../../tests/simulate/evolution/contract/test_guard_sweeps.py) 和[精度矩陣](../../tests/simulate/evolution/contract/test_accuracy_matrix.py) 提供重查入口；這些測試可重跑，不是歷史量測收據。現行的[門檻與 κ₂ 邊緣案例](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)和[預設選路](../../lib/zcu_tools/simulate/evolution/README.md#decision-graph)各有一節，完整序列精度先於耗時的取捨見 [ADR-0096〈Family 去留：合格只比耗時〉](../adr/0096-simulation-validation.md#family-去留合格只比耗時)。
