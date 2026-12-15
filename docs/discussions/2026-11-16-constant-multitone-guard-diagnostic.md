---
date: 2026-11-16
status: active
superseded_by: null
related:
  - docs/adr/0078-evolution-module-boundary.md
  - lib/zcu_tools/simulate/evolution/README.md
basis:
  - "repo base@5c78022c0e35721503a4721c2e153cc28bd0b77a"
---

# 常數雙 tone 的 secular guard 與唯讀診斷

## 結論

當時的 `multitone_rwa` 保留一階 endpoint kick，另用 secular 指標拒絕累積誤差可能超標的常數雙 tone。Kernel 和新增的公開唯讀查詢 `multitone_rwa_diagnostic` 共用實作與判定結果的形狀，各次呼叫仍獨立。這次不改選路價格、取樣列的放行條件或其他 family 的門檻。

## 考慮過的選項與比較

Kick 補的是省略 Fourier 耦合所留下的一階端點誤差；省略通道與保留通道之間的誤差仍會隨脈衝時間累積。舊放行條件曾接受 A16 固定模型、ground 初態、1600 ns 的脈衝。與獨立全 Hamiltonian Lindblad 解比較，最終完整 density 的最大絕對差是 `7.352059944e-3`，高於 `2e-3`。兩組參考解的差為 `3.335506316e-10`，低於 `2e-6`。兩組的 rtol／atol 分別是 `2e-10/2e-12`、`2e-12/2e-14`。

新 guard 用最終 Fourier mask，使 `ε_dom² × Ω_ret × T ≤ 1.476e-4` cycles。指標的分量、所用耦合與單位見 [Evolution README〈Constant pair RWA guard diagnostics〉](../../lib/zcu_tools/simulate/evolution/README.md#constant-pair-rwa-guard-diagnostics)。它是固定輸入校準出的指標，不是任意模型或序列的誤差上界。本文沒有記錄候選門檻或完整校準格。直接禁用常數雙 tone 會丟掉已合格的範圍。

## 如何核對最後一次判定

只回布林值分不出「不合格」和「還沒算到」。Restore 把耦合加回 mask 後，舊的 transfer／phase 值也不再描述最後的 mask。若還原後先遇到維度超限，查詢仍回算到的維度，但不拿上一輪的 omission 或 accumulation 冒充最終值。當時沿用 `RWAGuardMetric | RWAUncomputed` 區分算過與沒算過；same-port 是有效的拒收查詢；當時只有未知 port、非有限輸入、負 duration 或非法 budget 才拋 `ValueError`。放行、早退與輸入錯誤的驗收例見[公開診斷契約測試](../../tests/simulate/evolution/contract/test_rwa_diagnostic.py)。

若另寫一套診斷判定，門檻、早退或 restore 行為可能與 kernel 分歧。因此當時從 package root 提供查詢，沿用 `587eaedcd` 已分開的兩個模組：[`_rwa_fourier`](../../lib/zcu_tools/simulate/evolution/kernels/_rwa_fourier.py) 算係數，[`_rwa_numeric`](../../lib/zcu_tools/simulate/evolution/kernels/_rwa_numeric.py) 持有共用判定及暫存結果，隨 WorkPlan 釋放。沒有新增通用 trace、跨呼叫快取或 dispatch inspection。外部入口的理由見 [ADR-0078〈黑盒邊界是 simulate.evolution〉與〈演化工具的公開邊界〉](../adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)；數值 guard 和定價分開的理由見 [common-frame 步長價格討論](2026-11-14-common-frame-step-pricing.md)。

## 留下的問題

基準為 `5c78022c0`，guard 實作為 `587eaedcd`。原始 A16 工作檔未入庫，本文沒有記各列精確的量測 checkout 或邊緣案例的重複次數。下列是固定輸入的精度與拒收對照，不是計時或外推。guard 內側的兩相位案例用 `184.5 × (1−1e-6)` ns，指標為 `1.475998524e-4` cycles。最終完整 density 最大絕對差為 `1.014148242e-3`，兩級參考解差 `4.751899e-11`。外側用 `184.5 × 1.01` ns，指標為 `1.49076e-4` cycles，查詢拒絕，`587eaedcd` 當時固定 family 的 `Engine.evolve` 也拋出 `NoValidKernel`。現行 checked 查詢與實際演化的區別見 [ADR-0078〈前置條件、guard 與數值失敗〉](../adr/0078-evolution-module-boundary.md#前置條件guard-與數值失敗)。

舊輸出不能當正確解，否則會掩蓋近似誤差。永久拒收檢查不保存 A16 參考矩陣，也不為了拒收重算昂貴參考解；現行 [Evolution README〈Constant-pair guard evidence〉](../../lib/zcu_tools/simulate/evolution/README.md#constant-pair-guard-evidence) 分別連到 A16 builder、checked admission 測試與精度矩陣的 `test_constant_multitone_guard_edge_density`，後者使用 `constant_multitone_guard_case`，不是載波邊緣案例。當時沒有使用未提交的 FTF 參數。

固定案例沒有驗證日常 FTF 的 32、288、512 ns 與 1 µs，也不能代替預設選路、長序列或效能驗收。各項驗收仍須另備輸入並取得執行授權。未驗不等於不支援或錯解。
