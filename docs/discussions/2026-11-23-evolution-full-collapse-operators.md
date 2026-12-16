---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - 2026-11-23-frozen-physical-v2.md
basis:
  repo_commit: ed93e276713cd5e50e0630765678306575f078a5
---

# Evolution 保留完整 collapse operators

## 結論

2026-11-22，designer 代裁沿用 ModelSource 和 Engine 傳遞完整跳躍矩陣，使用者同日覆核接受固定 H 的引擎設計。固定 Hamiltonian 的 CPU `dop853` 在實際求解座標計算完整 dissipator。沒有顯式 jump 的列還走原路，不新增第二套數值入口或 Fock 專用型別，不全面更換 simulator source，也不在這一步交付連續磁通的完整跳躍矩陣。

## 為什麼方向率不夠

只以 `|Lᵢⱼ|²` 補回人口，會丟掉同一個 jump 裡的交叉項。腔從一光子衰減到真空時，完整 `LρL†` 還會把一光子 sector 的物質相干送到零光子 sector。物質與腔解耦時，把腔 trace 掉後物質相干應保持不變；方向率無法通過這項對照，換基也無法找回已丟掉的項。

沿用 ModelSource 能保留既有控制播放、換基與 dispatch，不必遷移沒有完整 L 的模型。獨立的 `NumericModel` 也能帶矩陣，但若直接接入引擎，就要另定 shift、準備與重播。新增第二套數值入口或全面更換 simulator source，兩案對重播與選路的改動都超出這一步所需。也不讓引擎持有 photon × matter 的 tensor 型別：光子排列屬於 caller，且 product basis 的省算分解不保證在一般 dressed basis 成立。

## 另案的 Purcell 對照

當時沒有用固定 H 或一光子截斷的結果替無驅動 Purcell 瞬時率背書。以 `ed93e2767` 的 `zcu_lab/simulation_envs/FTF/default.yaml` 取 24 個 retained states。DC 為 `[0.48, 0.2, 0.49] Φ₀`，R2 的 κ 為 `0.00691150384 ns⁻¹`，頻率調至 joint 1↔12 的 `7.206189513 GHz`。比較從 `|joint-12,0⟩` 出發，`P(12)` 為對光子數加總的 joint-12 布居。在 10 ns 觀察點，完整 H＋κ 參考算得 `P(12)=0.8702`，瞬時方向率模型算得同一機率為 0.000357。完整解在 40 ns 降到 0.0189，80 ns 又回到 0.7134；方向率模型沒有這筆回流。把同一 H 的光子截斷從 0–1 擴為 0–2，最大布居差是 `6.11e-4`，不能解釋這個反例。這是拒採候選近似的固定切片，不是所有失諧的判定，FTF 驅動段不在這次介面改動的交付範圍。原取捨調查、研究腳本與收據未入庫。

[完整 jump 的公開 density 驗收](../../tests/simulate/evolution/test_collapse_operators.py) 涵蓋固定 H 數值能力；引擎與 caller 的分工見 [ADR-0078〈黑盒邊界是 simulate.evolution〉](../adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)。完整 L 的凍結格式另見 [當時的 physical v2 存檔方案與後來的接替](2026-11-23-frozen-physical-v2.md)。
