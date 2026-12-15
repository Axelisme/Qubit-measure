---
date: 2026-10-18
status: active
superseded_by: null
related:
  - docs/discussions/2026-10-18-shaped-period-and-gates.md
  - docs/discussions/2026-10-18-two-tone-floquet.md
  - lib/zcu_tools/simulate/evolution/README.md
basis:
  - "repo main@f152eff67：研究整理的截止版本"
  - "repo@6aad06a85：sample-spacing controls 實作"
  - "repo@b0cb487f3：strong-ramp interaction-picture study 基線"
---

# Direct 積分：省掉 RHS 乘法、固定步長上限與 H0 相位

## 結論

截至 `f152eff67`，direct 積分用 Hermitian 對稱性省一次矩陣乘法，依 active samples 的間距限步長，並讓適合的單 tone rows 各自在 `H0` interaction picture 積分。這些做法保留自適應 controller，不靠放寬全域精度宣稱提速；gain grouping 會使結果可能依 batch 組成或 workers 而變，正式版未採用。

## 低載頻為什麼還是慢

294 MHz 工作點保留了 16 能階，能量跨度約 12.55 GHz。即使載頻低，lab-frame explicit RK 的穩定性仍可能受高能階相位限制；population 誤差小並不表示可以任意加大步長。F5 的強 ramp Rabi 原本就逐 row 積分並重設 adaptive history。Batch 只省 Python 呼叫，不共用 Runge–Kutta stages，不能將成本歸給最強的 row 拖慢整批。

## 每次求 RHS 少做一次矩陣乘法

實作 `9eeb1659a` 利用 `H` 和 `ρ` 的 Hermitian 對稱性，以 `Hρ` 和其共軛轉置組 commutator，不再另算 `ρH`。六個實際 rows 的單核 CPU 省 17.9–21.3%；兩 workers 的 Engine 比較中，density 差小於 `2.3e-13`。同 process 暖機後做 A/B，Engine 用新的空 prepare cache。計時止於 readout start，不含 ADC 或 noisy acquire，也不是 flux RHS 的效能實測。容差不變，原報告沒列各 pair 的其他程序負載占比，不能當獨占吞吐量。

## 用取樣間距限制步長，保留原樣本

實作 `6aad06a85` 把固定 0.1 ns 上限改成各 active envelopes 的最小取樣間距；continuous-flux 也納入 flux sample spacing，常數 envelope 不加限制。每 row 仍從受間距限制的 0.1 ns deterministic seed 起步。起步值不是 accepted step 的上限。演化保留原樣本與線性播放，在 row 邊界精確停步，不必在每個內部 knot 停步；因此沒保留未採用的 knot compression API、實作或專用測試。

局部容差選 `s=0.03`：`rtol=min(1e-4, s×budget)`，`atol=min(1e-6, 0.01×s×budget)`。`budget=1e-8` 的既有三 tone isolated-feature assertion 決定了係數。`s=0.04`、`0.05`、`0.1` 都沒通過，否決提高到 0.04 以上，不能以多數場景仍有餘裕作理由。這是實證校準的局部控制，不是全域誤差界。

最後的場景配對用 `d099d4893` 的舊 core 對整合版 `2ec7ef123`。兩 workers，同 process 暖機後用空 prepare cache，未見超出波動的退步。S6 的 wall 中位數增 0.31%、CPU 降 1.05%，wall 的範圍重疊。沒有記逐 pair 的其他程序負載占比。294 MHz 長段仍受穩定性限制，沒有靠放寬容差解決。

### Interaction picture 減少需要積分的 H0 相位

以 `b0cb487f3` 為基線，強 ramp 原型用 `σ=exp(+i2πH0t)ρexp(−i2πH0t)` 解析處理每個能階的 `H0` 相位。IP 加 gain grouping 的 F5（201 點、兩 workers）完整 acquire 從 4.679 降到 3.205 秒，省 31.50%，其他程序負載占比 5.53%、6.99%。21 點嚴格對照的 population 差 `2.13e-5`，第一個 Rabi peak 在同一 gain 格點。這是一組乾淨的原型配對，不是正式放行的實測。單獨 grouping 只省 2.12%；F15wide 只量了原型，沒有配對基線。

正式版（實作 `af446f697`，收整於 `12f9e96a3`）撤掉 gain grouping。只有非零 gain 的單 tone row 且不屬於同一 apply call 的 touching chain 時才走 IP。每 row 保留原 tableau、容差、0.1 ns 起步值和 active-knot 上限；其他 rows 保留 lab runner 與原 chain 路徑，continuous flux 不變。研究沒有給 touching chain、多 tone、零 gain 或 flux rows 同等的 IP 證據。

正式 F5 201 點的完整 acquire 有三組乾淨配對，兩版 wall 中位數為 5.056 → 3.768 秒，比 0.745；F15wide 2001 點為 0.922。其他 DOP853 場景符合當時 `≤1.02` 的不退步門檻，34 案 routing 不變。這是另一輪配對，不能拿原型的 4.679 秒當分母，也不是[常數週期原型的 gain continuation](2026-10-18-constant-period-builders.md#gain-continuation-有效carrier-continuation-無效)的收益；該原型的 IP 並非主要收益。

## 被否決的選項與理由

Gain grouping 讓同一 apply call 的 rows 或 worker 分割變化時，可能改變 trajectory、composition 或結果；因此不保留。正式版仍逐 row 控制步長，不共用 grouping 的 stages。

## 留下的問題

正式 IP 的 warm-disk 首用比值均 `≤1.02`。Cold-cache 各配對兩側的其他程序負載占比相差逾五個百分點，因此未得定論。13 個 DOP853 場景的新 JIT 入口各只有一個 signature；這是編譯機制的證據，不是冷啟動 wall 驗收。

另一輪正式環境的 worker 驗證用 294 MHz、21 點 flattop sweep，在同 process 做兩次完整目標暖機、新建 Engine，比一個與六個 workers。Evolve 中位數分別是 18.904、7.569 秒，快 2.50 倍，density 逐位相同，選路也相同。當時 host load 約 6.13–7.64，不能當獨占 scaling 曲線或 IP 的新增收益。

## 依據

原始工作檔未入庫，本文沒有記各原型、正式 IP 配對與 worker 驗證的精確量測 checkout。單 row CPU、Engine evolve 和完整 acquire 是不同計時邊界。[Shaped gate 中原樣保留的 F5 對照](2026-10-18-shaped-period-and-gates.md#gate-的-phase-nodes-由驗證決定)記另一條研究路徑。[雙 tone 的短／長段控制](2026-10-18-two-tone-floquet.md#問題)與[兩條路的成本配對](2026-10-18-two-tone-floquet.md#共用-certificate再比較-direct-與-floquet)說明 direct 在另一批輸入何時較便宜。後續 solver 條件見 [Evolution 的 kernel 表](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)，後續在每個作用中 knot 停步並重設步長的規則見[精度失敗與生命週期](../../lib/zcu_tools/simulate/evolution/README.md#accuracy-failures-and-lifecycle)。
