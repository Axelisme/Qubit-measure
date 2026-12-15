---
date: 2026-10-18
status: active
superseded_by: null
related:
  - docs/discussions/2026-10-18-direct-integration.md
  - docs/discussions/2026-10-18-planner-evidence-and-overhead.md
  - lib/zcu_tools/simulate/evolution/README.md
basis:
  - "repo main@f152eff67：研究整理的截止版本"
  - "repo@7fdd259ac、058963f1a：modal BLAS 與 frame 研究基線"
  - "repo@12f9e96a3：重掃與 direct-first screening 基線"
---

# 雙 tone Floquet：哪些側帶要留，何時改走 direct

## 結論

截至 `f152eff67`，BLAS 省下 modal apply 的逐項迴圈，frame 改寫省下平均化與 bath norm 的成本；長段強驅動還得保留近共振的側帶，不能只改算得多快。當時採用校準過的 retained-sideband 路徑，沒有宣稱證書約束原連續方程。短段的吞吐量場景經成對比較後改走 DOP853。

## 問題

同名的 S9 有兩套 201 點控制，量的是不同問題。

| 場景 | 輸入 | 要驗什麼 |
| --- | --- | --- |
| Throughput | 16 ns；Stark 500 MHz、nominal gain 0.02；probe 400–450 MHz、gain 0.0001 | 比成本。嚴格參考的 contrast 只有 `3.71e-10`，raw argmax 一樣也不足以辨認 Stark shift。 |
| Qualitative | 512 ns；Stark 約 7.289 GHz、gain 0.5，離 transition 500 MHz；probe 掃共振附近 ±8 MHz | 驗可見的 Stark peak。原 `k=0` averaging guard 不放行這個強長段。 |

不能把短段速度套到長段，也不能用小的 population 誤差替代譜特徵驗收。

## 為什麼先改 apply，再改 frame

以 `7fdd259ac` 為基線，原型用 BLAS 收縮 modal Dyson 的中間模式，frame、`k=0` 模型、micromotion 和 periodic fallback 不變。Throughput 的 201 點完整 acquire 從 191.343 降到 12.110 秒（15.80 倍）。兩 workers、native threads=1、CPU 0／1、獨立 process。原版完整暖機超過單 process 時限，兩側都只用同場景五點暖機再清 prepare cache。原型首跑的其他程序負載占比為 15.58%，重跑為 4.79%；採重跑與未受干擾的原版相比，不是三次中位數。21 點嚴格對照的 population 最大差 `1.48e-12`，原版與原型的完整 density 差約 `4.21e-19`。Raw peak index 都是 15，仍不能據此驗出短段的 Stark shift。

### Frame averages 與 bath norm

較早的 frame builder 驗收只量了五點。`dcdc02353` 對 `58ca8b968`，兩 workers、同 process 完整暖機後交錯三次，acquire 中位數 15.462 → 9.214 秒，classification 中位數 10.393 → 4.153 秒。該輪摘要沒列逐 pair 的其他程序負載占比，不能當獨占吞吐量。量測只驗五點，未補驗 201 點，也未解決 Stark shift。

下一個原型以 `058963f1a` 為基線，用 Hilbert contractions 取代大型 Liouville einsum，bath norm 改算較便宜的保守上界，共用 `±k` 的 norm 工作。三組低負載交錯配對的 throughput acquire 中位數是 11.06 → 8.43 秒，frame 約 4.1 → 1.46 秒；主機還有其他負載，不能當獨占吞吐量。Qualitative 的 frame 只占 0.5%，不是主要瓶頸。繞過 guards 的 oracle 曾顯示 115.6 → 6.6 秒，約 17.6 倍，沒有證明可放行，未直接採用。

## 修正 divisor 與步長的浮點下限

Admission 研究找出 oracle 的符號錯誤。依當時的生成元與 FFT 慣例，divisor 是 `ikΩ−λᵢ+λⱼ`，不是 `ikΩ+λᵢ−λⱼ`。修正後，近共振 bath 項不再有 `1e-6` 級的平均化上界。當時找不到能便宜放行 qualitative 的 omission guard，問題不只是 Dyson remainder 太保守。

Periodic integrator 另有一個獨立缺陷，把每步積分的誤差門檻 `tolerance×step` 壓到浮點捨入以下。兩能階解析重現例在 time 約 0.562 ns、step 約 `3.56e-17 ns` 卡住，估計誤差約 `7.40e-18`，要求卻約 `6.95e-29`。接受步驟和控制下一步長都改用 `max(tolerance×step, 8×eps64×max(1, max|channel|))`。只改接受判定，controller 還是會繼續縮步。這個解析重現例支持捨入修正，不支持放行失敗的 omission 原型。

### Retain resonant sidebands，拒絕過大的 residual certificate

R 原型在 modal interaction picture 積分保留的近共振 bath／probe edges，只為其餘快速分量求 omission bound。Qualitative 201 點 acquire 為 108.334 → 10.341 秒；21 點嚴格對照的 population 差 `7.76e-7`，peak index 同為 10。另一個 P 原型按 density 估 residual envelope，上界 0.109912，超過 `1e-3` 的段落 budget，也超過 `1e-2` 的 population allowance。三角不等式丟掉相位抵消；抽樣 residual 小不能代替上界。

採用的是 R：其 finite-Fourier bound 約 `9.05e-4` 至 `9.32e-4`。正式實作 `b314e021c` 只在原 Duhamel guard 拒絕後再試這條路；在 `|k| ≤ 4` 內保留 `|divisor| ≤ 0.1/ns` 的 edges，沒有第二個更大的 window。每份證書涵蓋完整 2 MHz probe bin，不只中心頻率。正式 qualitative 201 點配對為 95.10 → 10.04 秒，其他程序負載占比 1.1%、5.6%。21 點和 201 點都由 DOP853 改走 Floquet，其餘 34 案未改 routing。這不是原型的同一組分母。

未認證的部分是 Fourier 格點外的 aliasing tail、完整 finite-Fourier generator 的 contractivity、ODE 全域誤差，以及 norm 和 eigensystem 計算的 directed rounding。嚴格的局部容差和回歸比較可作校準，不能補成這四項的證明。

### 共用 certificate，再比較 direct 與 Floquet

Bath 和 modal basis condition 不隨 probe bin 變化。正式版每個 certificate set 只算一次，再合併各 bin 的 probe 部分。實際 acquires 的 [certificate 四項 `q/r/e/tail`](../../lib/zcu_tools/simulate/evolution/kernels/_floquet_sidebands.py) 最大差為零，36 案 routing 不變。Qualitative 201 點的一組乾淨配對為 10.503 → 8.055 秒，其他程序負載占比 5.70%、5.64%；之後 committed-tree 的配對仍受干擾。這份共用當時已實作。

下一輪在 guards 前固定排序。估價看 duration、dimension、spectral width、有符號的 carriers、gains、quadrature norms、budget、整個 acquire 的 frame 重用與不同 probe bins 的數目；不讀 density、cache 冷暖、workers 或 chunks。Throughput 201 點的兩組乾淨配對為 10.043 → 1.760 秒、8.639 → 1.509 秒，比值都約 0.175，改走 DOP853。這推翻固定 Floquet-first，不是 modal BLAS 的 15.80 倍重測。

Qualitative 仍走 Floquet。Wall 配對有 7–11% 的差，但受其他程序干擾。工作 traces、九份 certificates、prepare keys、apply composition、chunks 和 density hash 都相同，只多 0.34 ms 的 cost-key 工作，未據此判定實質退步。

## 留下的問題

成本排序只用 16 能階的 S9 校準，約 0.5 與 7.29 GHz、16–512 ns、gain 0.02–0.5。其他 spectra、ports 或 dimensions 的最佳順序仍是外推。Qualitative 即使已共用 bath，guard 仍是瓶頸；其診斷 CPU 占比見 [R6 重掃](2026-10-18-planner-evidence-and-overhead.md#重掃只用來找瓶頸)，不要當成 A/B 收益或放寬 guard 的理由。

## 依據

原始工作檔未入庫，整理時沒有新增數值驗證。`12f9e96a3` 是重掃與 direct-first screening 的基線；本文沒有記各原型與每組正式配對的確切量測 checkout，不能用實作或收整 commit 代替。

[Planner 的完整 acquire 驗收](2026-10-18-planner-evidence-and-overhead.md)說明為何成本校準不能代替端到端配對；[Direct integration 研究](2026-10-18-direct-integration.md)記 DOP853 在其他場景的局部容差校準，不是 S9 換路的精度證據。[Evolution 的 kernel 表](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)供查後續的數值契約，不是這些舊配對的驗收證據。
