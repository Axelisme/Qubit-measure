---
date: 2026-11-18
status: active
superseded_by: null
related:
  - 2026-11-18-ftf-dynamic-dimension.md
  - ../adr/0078-evolution-module-boundary.md
  - ../adr/0072-module-boundaries.md
  - ../../zcu_lab/simulation_envs/FTF/field-guide.md
  - 2026-11-17-dop853-speed-route-summary.md
basis:
  repo: c04fb38231de5aa65d01aba931a48db13d48d093
  external: none
---

# FTF 模擬的子空間約化：各做法的結果與結案

## 結論

2026-11-18，使用者同意結案：不在 `Engine.evolve` 做自動截斷，`retained_levels` 當時仍由使用者指定固定維度。選最低能量的 24 態在一般 FTF 單 tone 掃描有效，但當時要求 guard 在整個參數空間都不得放行超標，未找到便宜而能提供這項保證的逐點 guard；雙 qubit 同時打成形 X90 的長序列，試過的約化方法都不划算。同日[動態維度方案](2026-11-18-ftf-dynamic-dimension.md)把設定改成上限，符合條件才由 FTF runtime 用 pilot 選維度，Engine 仍不約化。

## 怎麼比較

使用者請 agent 多輪試作子空間和 GPU 優化，自行選方法，使用者只看效果。要求是在固定預算下找適用場景，不為了某種算法改預算。這次子空間研究原用完整 density 最大絕對元素差 ≤`2e-3`。固定預算的驗收見 [ADR-0096〈歷史控制與精度驗收〉](../adr/0096-simulation-validation.md#歷史控制與精度驗收)，正式選路與 guard 的責任見 [ADR-0078〈前置條件、guard 與數值失敗〉](../adr/0078-evolution-module-boundary.md#前置條件guard-與數值失敗)，模型宣告的責任見 [ADR-0072〈模擬器是封閉的子模塊，模型由使用方聲明〉](../adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)。

下列原型比較以 `c04fb3823` 為 repo 基準，皆為非獨占單次計時。模型取自 `tools/family_pareto_settings.py`，樣板當時為 local 4×4×4、retained 24。獨立參考是 tests 的完整 Lindblad interaction-frame、不做 RWA，兩級容差互比 ≤`2e-6`。各原型、逐點收據與報告都未入庫；表內數字取自各次原型報告。參考解的當時路徑為 `tests/simulate/evolution/contract/interaction_reference.py`。

## 單 tone FTF 掃描

Tracked FTF、固定 DC，parent 64 態；F1 charge 單一常數 tone，基準 5.4437 GHz、gain 0.1、40 ns。一般掃描是 length 20–80 ns、gain 0.05–0.15、carrier ±50 MHz，各做 5、21、101 點；壓力掃描為 carrier ±200 MHz、length 20–500 ns。速度基準取最低 32 態的 Engine 預設，均選 `floquet_period`，約 19 ms/點。

| 做法 | 結果 |
| --- | --- |
| 依 one-photon、two-photon 與 bath 閉包非連續選態 | 第一案選 11 態、差 `1.286e-3`。演化 4.77 ms 對 20.62 ms，選態本身 224 ms；選態先降為 31–53 ms，再用只算 seed 的 two-photon 近似降到 8.5 ms，選態不變。5 點 gain 聯集 11 態，12.68 對 19.08 ms/點、差 `1.873e-3`；length、carrier 差 `3.11e-3`、`5.17e-3`。壓到每點 `1e-3` 需 ≥36 態，反比 32 態慢。 |
| 二階 Floquet–Schrieffer–Wolff | 最小虛態分母 `5.70e-4` GHz，drive／分母 1.84–2.86，不在微擾區，差反升到 `4.93e-3`。 |
| 取能量最低 N 態 | 三種 5 點掃描的 15 點，N=24 全在 `1e-3` 內，最大 `3.0e-4`，成本約半；N=17、20 的合格數只記 6／15。相鄰 N 互比停在 N=17，9／15 點實際超標，原因是兩版共同刪掉的活躍態看不到。 |
| 三點 pilot 選 N | 從 24 起，對 32 態以 `5e-4` 判斷，過試 20、不過試 28。11／11 次與比較 64 態的選擇一致。一般掃描取 24，carrier ±200 MHz 取 28，此處 24 差 `2.21e-3`。含 pilot 的總成本／32 態，5 點 1.17–1.27、21 點 0.67–0.69、101 點 0.54–0.55；另一 flux 點的 21 點為 0.68。三點不能替中間點做 guard。 |
| 逐點 defect／Duhamel 誤差界 | 將初態差的 trace norm 加上完整 32 態方程殘差的 trace norm 時間積分，界住 32 態解與近似軌跡之差的 trace norm。零階以截斷軌跡作近似，界 `1.3e-2` 至 2.3，過鬆。一階修正的界用梯形取樣，109 點中 81 個「界」低於實際誤差，不能當嚴格界；成本中位為截斷演化的 304–748 倍，超界就退回的方案總計是全用 32 態的 510 倍。 |
| 改用熱初態 | 0.05 K、32 態的 DC Gibbs density，最小 weight `7.64e-8`。三種 21 點一般掃描皆選 24，初態投影差 `6.84e-6`，全掃描最大差為 `1.13e-4`、`7.65e-5`、`7.32e-5`，成本比 0.67–0.69，與純態相近。 |

非連續選態的 length、carrier 不過，二階 Floquet–Schrieffer–Wolff 也不過，兩案未採。三點 pilot 若只比較 M=20／24／28／32、建議使用者改成最小合格 M，不會直接加速；當時欄位指南已有手動選 M 的依據，[現行 Truncation 小節](../../zcu_lab/simulation_envs/FTF/field-guide.md#truncation)改說明維度上限，另做選維工具可單獨提案。寬 carrier（±200 MHz 以上）或中間磁通需 28 態，當時沒有自動提醒。

## 雙 qubit 長序列：主分量仍擴到全空間

同模型、32 態、Gibbs 初態、保留 bath；Gaussian X90 pair、單邊 tail 與 CZ 共四類 gate。RB depth 500 的 max_pairs inventory 含 2,581 gates。含四類的 9-gate prefix 用 32 態 `dop853` 實測 20.3 秒；32 態基準另列誤差 `8.5e-6`；depth 500 約 5,830 秒是按 gate 數線性外推，不是整條實測。

- 舊選態器在 Gibbs 初態保留全 32 態。前四個計算態雖合計 99.06% population，每一態仍有非零 population。
- 以 ε=`1e-4`、`1e-5`、`1e-6` 截掉並凍結小 population，X90 pair 的閉包仍是 32 態。單 gate 最好是 tail_f1 的 26 態，快 1.507 倍，凍結差 `1.486e-6`；從 9-gate prefix 外推只快 1.012 倍。
- 使用者指出有分佈的初態未必每個分量都要納入演化維度。研究以分量分解試作：初態對角、演化線性，可以分開演化各純態，再按初始機率相加。依 dominant coupler level 的三組權重為 0.99595、0.00403、`2.0e-5`，pair 閉包為 32／30／20，9-gate prefix 為 32／32／26。三組分算慢 2.6 倍，只凍結最小組仍慢 2 倍，最大組本身就需 32 態。
- 使用者也提議找解耦子塊。Dressed 32 態下 F1、F2 的 496 個非對角驅動元全部非零，各有 371、357 個高於各自最大值的 `1e-3`；最大值 0.045、0.048 GHz。依 coupler level 分 16／13／3，塊間最大元 0.024、0.037 GHz，與塊內同級，bath 還有 590 條跨塊通道。忽略跨塊 coherence 只快 1.09 倍，9-gate 誤差 `2.38e-2`；保留就回到 1,024 個 density 座標。

使用者另外裁定超長序列預算為 max(2e-3, 3.9e-6 × gate 數)，上述 depth 500 約 `1e-2`。在這個案例，放寬預算不會減少 X90 pair 所需的維度，分塊誤差仍超過新預算。當時只量 Gibbs 初態；若主動 reset 接近 |00⟩，分量結構會變，未做該對照。

## 為什麼不能只留實驗常用的兩三態

有效模型經量測擬合，較高能階的虛躍遷效應已折進參數。FTF 則直接由電路參數計算，不做 RWA，必須把相關高能階留在基底才算得出虛躍遷效應。被截掉的未激發能階仍會經近共振虛態改變相位，百 ns 脈衝的差可超過 `2e-3`。F1、F2 的 0→1 約 0.60、0.30 GHz，coupler 激發高數 GHz，charge 又會連接不相鄰態。CZ 所用 |1,1,1⟩ 在整數磁通附近能量排序第 23–24，中間磁通最高第 28；[現行 Truncation 小節](../../zcu_lab/simulation_envs/FTF/field-guide.md#truncation)可查 CZ 目標態的排序與工作點依據。
