---
date: 2026-10-18
status: active
superseded_by: null
related:
  - docs/discussions/2026-10-18-constant-period-builders.md
  - docs/discussions/2026-10-18-direct-integration.md
  - lib/zcu_tools/simulate/evolution/README.md
basis:
  - "repo main@f152eff67：研究整理的截止版本"
  - "repo@4390788a4、058963f1a：ramp handoff 與 phase-adaptive 研究基線"
  - "repo@b0cb487f3：physical carrier interpolation 研究基線"
---

# Shaped period 與 gate 的準備成本

## 結論

截至 `f152eff67`，shaped Sambe 沿用 guard 已建好的資料，gate 依探針結果選相位格點；只有符合窄頻條件的載頻群組才插值，寬掃仍走原來的求解路徑，不做載頻插值。普通週期表、gate-cache 和共用 ramp spectral family 的重用單位與建置成本都不同，研究沒有找到共同的最低重用次數。

後續算法的適用條件見 [Evolution kernel 表](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)，拒絕後的順序見[選路圖](../../lib/zcu_tools/simulate/evolution/README.md#decision-graph)。不要從舊試驗推導後續模組分工。

## 為什麼不設共同的 reuse 門檻

長 ramp 的重用次數不多，仍不一定是 direct 較快；短 gate 則可能光建相位表就比套用貴。固定 `reuse ≥ 10` 或排除 `reuse ≤ 2` 曾漏掉數值 guard 可接受的候選。早期研究比較 1、2、5、9、10、20 次重用，以及不同頻率、時長和實數／複數 envelope。普通週期表按 period band 計數，gate 按完整 gate key，Sambe 按 spectral family；這三種數字不能互換。

研究支持分別估 gate-key 和 period-band 的成本，不讀演化中的 density。普通 table 只建實際用到的 port；fractional tail 改用 compiled strict runner，gate 加了 Strang guard。成本排序只決定候選是否值得試，沒有取代 harmonic、amplitude 或 dissipative split 的數值檢查。

## Guard 建好的資料直接交下一步

Shared ramp family 讓多個 carriers 或 envelope rows 沿用 spectral preparation。當 guard 判定收斂，就把資料交給 prepare／apply，不再重建。不能把 guard 已付的建表成本當免費，再替後續步驟建一張同樣的表。

實作 `058ed0f52`／`4a41594ff` 對 `4390788a4` 的 A/B，在同 process 暖機後交錯，每次新建 Engine，prepare cache budget=0，用兩 workers。2001 個頻率、每頻率兩段 1 µs ramp，耗時從 41.391 降到 28.359 秒，density 逐位相同。沒有各 pair 的其他程序負載占比，不能當獨占吞吐量。五個 flux × 2001 frequencies 的全部 ramps 仍需 163.403 秒。當時 60 秒目標只計每個 flux 的兩段 ramps，不是五個 flux 的完整 acquire，也不含同一弱 pulse 的 plateau 和 readout。

`f4309632f` 移除了 shaped `reuse ≤ 2` 的排除條件，讓 real shaped 候選試數值 guard；`subdivisions > 32` 仍先拒絕，免替已知不合適的 row 建 spectral data。34 個場景中九案改走 shaped Sambe。F6 選路未變，新增 guard 為 0.00078 CPU 秒，占 acquire CPU 的 0.033%。當時的 wall 配對受其他程序干擾，F6 的不退步證據是工作量，不是乾淨的 wall 中位數。

## Gate 的 phase nodes 由驗證決定

以 `058963f1a` 為基線，原型把每 gate key 的 16 次相位積分改為六個 nodes 加一個獨立 probe，時間積分 tolerance 不變。在 201 點、兩 workers、native threads=1、完整目標暖機後清 cache 的獨立 process 交錯配對中，最後一組 F9 Ramsey 省 31.28%，F10 echo 省 34.49%；另一組有效配對分別省 25.43%、33.25%。

原型沒有改 F5 強 ramp Rabi；該對照的 6.56% wall 差不是優化收益，也沒找到省至少 20% 的 F5 候選。[Direct integration 的 F5 旋轉座標比較](2026-10-18-direct-integration.md#interaction-picture-減少需要積分的-h0-相位)記後來採用的另一條路。正式 phase-adaptive gate（收整於 `484cdbb97`）用了兩個獨立 probes，而非原型的六加一；原 16-node builder 當時仍作保守 fallback。後來刪除了 `gate_cache`；見[長序列的速度比較與移除理由](../simulator-attempts/2026-12-07-gate-cache-long-sequences.md#為何否決)。

## Narrow carrier 的 physical blocks 可以共用

`b0cb487f3` 基線的原型插值 coarse／fine physical Fourier blocks 與 amplitude-Chebyshev／Fourier coefficients，不插值 eigenvectors，也不對齊其 gauge。每段用六個 Chebyshev-Gauss nodes 建多項式，以三個獨立 probes 檢查 Frobenius-sum defect `≤1e-7`，未通過就二分。這是抽樣校準，不是區間上的嚴格誤差界。

F4 窄頻頻譜的 2001 點完整 acquire，原型首跑 39.476 → 29.546 秒（省 25.15%），重試 38.968 → 28.702 秒（省 26.35%）。兩組的其他程序負載占比均逾 20%，結果不具定論。

正式版（收整於 `f6230c993`）先依 model、level、port、bound、subdivisions 分組。整組同號、不同載頻超過九個，且兩端的絕對值比不超過 1.1，才插值。Workspace 按 evolve 計費，資料不保留到下一次 acquire。後續方式見 [載頻群組與 workspace 壽命](../../lib/zcu_tools/simulate/evolution/README.md#facts-and-algorithm-groups)。正式 F4 乾淨配對為 28.12 → 19.56 秒，其他程序負載占比 6.1%、5.9%；eigensolves 從 12006 次降為 54 次，physical holdout 差 `3.9e-13`。這不是原型的同一組分母。

## 被否決的選項與理由

- **寬頻也插值。** F15wide 掃 50–7000 MHz；原型首跑慢 15.96%，重試慢 9.29%。寬頻需要太多 nodes 與 probes，沒省下 eigensolve，還增加同步與驗證。正式版因整組太寬而直接略過插值，仍是 9438 次 eigensolves，workspace 為 0 B，不是試過插值才發現無收益。
- **外推 F4 或 gate-cache 的收益。** F5 沒找到達門檻的候選，寬掃原型退步，弱 pulse 不能用僅計 ramps 的 60 秒證據代表整條序列。F5、寬掃和完整弱 pulse 都是不能把 F4 或 gate-cache 的降幅外推到所有 shaped 輸入的反例。

## 留下的問題

普通 `period_table` 的 adaptive counts 在重掃後停止，沒做原型，見[重掃與停止條件](2026-10-18-constant-period-builders.md#沒有再做的量測)。最寬掃描的 shaped Sambe guard 當時仍貴，這些試驗也未建立跨 evolve 或跨 acquire 的 workspace 契約。相位、載頻、振幅探針只能量抽樣 defect，並未給出連續域的嚴格界。

## 依據

原始研究工作檔未入庫，整理時沒有重跑。文中區分研究基線、實作或收整 commit 與配對結果；本文沒有記未入庫原型與每次重跑的確切 checkout。F4、F5、F9、F10、F15wide 都是當時的固定場景，不代表同名實驗都會有相同收益。
