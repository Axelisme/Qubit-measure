---
date: 2026-11-16
status: active
superseded_by: null
related:
  - docs/adr/0078-evolution-module-boundary.md
  - lib/zcu_tools/simulate/evolution/README.md
  - docs/discussions/2026-11-16-floquet-kept-price.md
basis:
  repo_commit: f33f7b51ff5d52326eb6db3c45f6cc4e44694f96
  external_sources: none
---

# Floquet 提前拒絕，單次 evolve 內重用 frame

## 結論

使用者 2026-11-16 要求找便宜的 dispatch 手段。當時沿用[早期 Floquet 對 sideband 證書的限制](2026-10-18-two-tone-floquet.md#retain-resonant-sidebands拒絕過大的-residual-certificate)，採用兩項不改放行的做法：把已能判定的拒絕提前，並在一次 evolve 內重用 exact-key frame。不用拒絕機率改價，不跨 key 或 evolve 存 frame，也不加建 frame 前的 trace 下界。

## 先分清哪一條會拒絕

[價格重校](2026-11-16-floquet-kept-price.md) 能減少錯排候選，仍省不掉首選白做的準備：原本先解一週期 ODE 並建 frame 與 sideband 資料，之後才逐列判定。放行時 apply 可沿用準備；拒絕時準備白做。調查起初把 sideband 拒絕當整個 Floquet 拒絕；其實 legacy mask 過了就放行，modal 或 periodic 只決定播放路徑。Legacy 不過才看 sideband eligibility 與 bound。所以找到 sideband 必拒條件，不等於可以拒絕整個 family。

Staging 不新增 predictor。Frame residual／overlap 或 eigensystem 先查，失敗就不準備成功路徑資料。Legacy 拒絕後，原有 `spread*T > 14`（`spread` 是 `L0` 特徵值實部的全距，`T` 是列時長） 提到 sideband candidates 和 probe-bin 證書前。證書累加的項非負，只有部分 bound 已超過 `0.95 * budget` 而且同 bin 待判列全必拒才短路。第一次 ODE 還是得解；這和[前案只用階段計時估算的 bath-only 提案](2026-11-16-floquet-kept-price.md#當時沒有採用的捷徑)不同。

## Staging 前後的實測

Staging 的實作落地為 `17bbe542e`。合併前要驗公開 Engine 收拒等價、拒絕時間確實下降。對照用 tools 的合成模型，沒有使用者 FTF 設定。公開 Engine 的七種情境共十列，比較 legacy 或 sideband 放行、全拒、同 frame／bin 混合 gain 或時長；family 與收拒逐列相同，density 與 base 相差不逾 `2e-12`。

| 輸入 | 拒絕時間 |
| --- | --- |
| Single 12-level，兩輪 ABBA 補測 | warm median 0.639 → 0.574 s，−10.26% |
| Single 16-level，同樣兩輪 ABBA | warm median 2.675 → 2.348 s，−12.22% |
| 其餘四個有效原始對照，每側一次 | 下降 8.41–18.84% |
| 完整 simulator benchmark | 最大 wall 增幅 +4.87%，各 wall／CPU 增幅皆低於 10% |

第一次 single-12 曾出現 +160.07%。沿用原輸入，拆開首次與 warm 補測後，兩側都有約 1.3 s 的首次額外成本，warm 沒重現退步。Fresh process 不等於空 disk cache，當時沒有 profiler，不能把額外成本拆給 import、JIT 或機器碼載入。

## 為什麼重用 frame 而不是記負向 row

拒絕重算 spike 以 committed `INTEGER_MODEL` 16 態建共用 prefix、各自 deferred 的兩條 timeline。每次 evolve 三次進 guard，只有兩種 frame ODE input。自然相位的三個 row 彼此不同，frame 卻重建一次；刻意對齊相位才出現完全相同的負向 row。這是人造 exact-repeat workload，不代表一般批次的重複率。

WorkPlan 因此持有 exact-key frame，讓 prefix 與 deferred 的不同 classify 共用；同一 classify 內原本已去重。Key 用 source 身份、budget 與完整 prepare key。有效、無效及全列被拒的 frame 都可重用，但 row 還是各自判定。Frame key 不含時長，前次保留研究的入庫混合時長批次 11 列有七列放行；若重播前已因一列拒絕而把整個 key 封掉，就會錯擋 7/11，這是反事實推導，不是 memo 實測，也不排除已證明的 frame-wide invalidity。不同 Stark input 沒有共用證書；只存負向 row 又省不到自然相位的 frame 重算。單次 evolve 的 spike 不證明跨呼叫重算，須有實際重算證據才再議拒絕記憶。屆時要區分 exact row refusal 與已證明的 frame-wide invalidity，唯讀觀察不能改變未來選路。

Frame 重用落地為 `f33f7b51f`。自然相位 workload 兩側各用兩個 process，十六次 evolve 的 family、拒絕列數和 density 完全相同。每次建 frame 由三次變兩次，warm Floquet prepare CPU 約 1.99 → 1.33 s，約少 33%；完整 warm wall 中位數只少 0.61%，完整 benchmark 最大 wall 增幅 +3.90%。兩次改動的完整 benchmark 都沒有超過 10% 的退步；兩次局部收益也不能加總成整體加速。改動段的效益看同 workload 公開 telemetry；總 wall 用來驗整體不變慢，見[早期 planner 的驗證邊界](2026-10-18-planner-evidence-and-overhead.md)。

首次呼叫須比相同 Numba disk-cache 狀態。原首次比較 +16.55% 混合 branch 冷熱 process，base 卻是熱。覆核同一輪 process 記錄、比同樣熱 disk cache 的首次中位數，base 47.38 s、branch 47.04 s，約 −0.7%。不是刪冷樣本或放寬門檻。[Numba cache 命名規則](../../lib/zcu_tools/simulate/README.md#numba-machine-code-cache) 說明為何不同版本第一次啟動的成本不能混在 warm 比較。

## 為什麼沒做 pre-frame predictor

候選 `spread(Re λ) ≥ −Re(trace(L0))/(d²−1)` 在理想 unitary frame 和零模條件下有機會只用 rates 與 coherence decay，不先積分。實作還需要 rotation 誤差、捨入方向的單側證書，並獨立證明 legacy 必拒。Spike 的入庫單一 fluxonium 八個歷史拒絕列中，predicate 命中 0/8，最大 lower-bound×duration 為 0.558，離 14 很遠。沒有一列證明拒在目標 `spread*T` 分支，因此分支 recall 的分母為零，不能報 0/8 recall 或宣稱可靠。當時停做，待真有此分支的案例才重開，證書仍須補。

按時長或 condition number 一刀切也不行：有相同時長一收一拒的例子，condition number 不能單獨預測 bound。拒絕機率也不是必拒證明；用它改價或一律 direct-first，可能跳過某個放行又更快的 Floquet 候選。本篇不收錄使用者工作設定或其衍生數字。

## 依據

本文沒有新增模擬量測。原始工作檔未入庫，本文沒有記各對照的精確量測 checkout、原逐列收據或門檻 14 的選值過程；staging 和 frame 重用的落地 commit 不是量測收據。現行準備壽命見 [ADR-0078〈損耗漂移下的結構與 preparation lifetime〉](../adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime)；[準備 facts](../../lib/zcu_tools/simulate/evolution/README.md#facts-and-algorithm-groups)和[路由 telemetry](../../lib/zcu_tools/simulate/evolution/README.md#routing-telemetry)說明如何解讀 `prepare_builds`，不是上述收據。後來新增的[實際狀態放行](2026-12-13-floquet-state-bound.md)是另一條路徑，並未改用這次未採的 trace 下界。
