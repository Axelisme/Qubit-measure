---
status: accepted
---

# 0071 — Coherence 的頻率、時間與損耗單位

## 共用單位契約

**規則。** `simulate.fluxonium.coherence` 與 Notebook analysis 用同一套物理單位做 forward、pointwise 反解與擬合，不用比例常數把兩邊的誤差抵消。

- Hamiltonian 的 `EJ`、`EC`、`EL` 與本徵能以 `E/h` 表示，單位 GHz。躍遷頻率 `ν` 是 cycles/ns；角頻率 `ω = 2πν` 是 rad/ns。換成 Hz 或 rad/s 各乘 `10⁹`。
- 溫度用 K。熱因子的指數用 `hν_Hz/(k_B T)`，等於 `ℏω_SI/(k_B T)`，不能把以 cycles 計的頻率當角頻率。
- 衰減率 `Γ` 用 ns⁻¹，時間 `T1 = 1/Γ` 用 ns。獨立通道加的是 rates。寫 `Γ = |〈i|O|j〉|² S(ω)` 時，若 `O` 無量綱且 `S` 已含完整耦合前因子，`S` 須用 ns⁻¹。頻譜要和 noise operator、Fourier 慣例及頻率單位配對，不能在最外層 T1 補少掉的 `2π`。
- `Q_cap`、`Q_ind` 是各自損耗模型的物理 quality factor，不吸收 `2π` 作 fitting scale。Pointwise `Q_qp = 1/x_qp`，不是 resonator 的 energy quality factor。
- Scqubits 用 GHz 時計算出的 coherence time 已是 ns。Caller 不乘 `2π`，換成 μs 才除以 1000。有限溫度的 T1 須說明是否合併 upward 與 downward rates；比較 fast 與 slow helper 時用相同設定。

**依據。** 使用者 2026-10-14 要求以這份單位查核建立 ADR，並修正 helper。Scqubits [Coherence Times Guide](https://scqubits.readthedocs.io/en/latest/guide/noise/guide-noise.html)明示 `1/GHz = ns`；[v4.3.1 的 noise 實作](https://github.com/scqubits/scqubits/blob/v4.3.1/scqubits/core/noise.py)在 rate 計算已轉換角頻率，直接回 rate 倒數。API docstring 的 system units 措辭不夠明確，不能單憑它加外乘。驗收保留[獨立 SI／LC 絕對時間](../../tests/simulate/fluxonium/test_coherence_units.py)；fast 與 slow 相等，或用同一 helper 生成資料再擬合，都不能證明單位正確。保留舊 scale 雖能重現部分擬合，但同組物理參數會與 raw scqubits 算出不同時間，因此不留 legacy scale 開關。

歷史 samples 和 fitted parameters 不自動遷移。舊 fit 需重擬或查來源；在固定溫度、單機制且 bounds 未約束解的情形，舊 `Q_cap`／`Q_ind` 可為物理值的 `1/(2π)`，舊 `x_qp` 可為 `2π` 倍。有固定參數、多機制或 bounds 約束解時，不能據此批次換算。[T1 fit 單位審核](../../lib/zcu_tools/notebook/analysis/t1_curve/README.md#既有-fit-的單位審核)說明有問題的 helper 特徵，不能僅靠已存數值辨認來源。實測 T1 不因理論 helper 修正而改變。[T2 擬合](../../lib/zcu_tools/notebook/analysis/t2_curve/README.md#fitpy--joint-pure-dephasing-fit)用實測 T1 從 T2 rate 扣除 relaxation rate，與[畫 model T1 的 ceiling](../../lib/zcu_tools/notebook/analysis/t2_curve/README.md#basepy--notebook-plotting--common-analysis-helpers)不同。

## Pair lifetime 與 manifold model T1

**規則。** Pair lifetime 是指定兩態的 `1/(Γ↓ + Γ↑)`，描述其人口回到平衡，不含經其他能階的 cascade。`simulate.fluxonium.coherence` 的 manifold forward 回全部衰減模，不替 Notebook 選 fit 用的模。`notebook.analysis.t1_curve` 以主模衰減率的倒數作 model T1，次模佔比只供診斷，不對量測 delay 窗內的曲線另擬單指數，也不提供 pair forward 選項。見 [coherence 的回傳值與排序](../../lib/zcu_tools/simulate/fluxonium/coherence/README.md#回傳的模)及 [Notebook 的選模、非單指數診斷與低溫反例](../../lib/zcu_tools/notebook/analysis/t1_curve/README.md#manifold-forward-與非單指數診斷)。

兩種 forward 共用上節的單位與損耗定義，不保證模型 T1 相等。兩態 manifold 可退化成 pair；多態時熱激發和 cascade 可改變衰減，低溫也不能當作等價的保證。Pointwise Q 仍用 pair 反解；若 `Γ12/Γ10` 不小，只供粗估與初值。額外 relaxation 通道由 Notebook 加在選出的模上，不送回 manifold rate matrix。

**依據。** 使用者 2026-10-28 核准 manifold fit 與次模診斷，並讓計算工具只回傳各模，分析端決定用哪一個。這避免把 fit 的選模政策塞進通用工具。

## Purcell 的 linewidth 與雙向時間

**規則。** 底層 `purcell` 回指定 initial→final 的 directional escape lifetime。兩態 flux sweep `calculate_purcell_t1_vs_flux` 合併雙向熱平均率，回 `1/(Γeg + Γge)`；Notebook 用這個總率加總損耗通道，不用單向逃逸時間。輸入 `kappa` 是 `κ/(2π)` 的 linewidth，單位 GHz，進 rate 計算用 `2π kappa`，單位 ns⁻¹。

保留依 dressed-state 能量差分開吸收與放出的 bath 模型。維持原模型的零溫極限：有效耦合非零且有可用衰減通道時，仍有 spontaneous emission。不改用完整 `a+a†` bath，也不把兩種 operator 的所有方向相加。Bath 的能量交換方向和 qubit `e→g`／`g→e` 方向不同；detailed balance 按相配的躍遷核對，不對跨頻率的熱平均強套單一 Boltzmann ratio。這個兩態入口不計更高 qubit 態的熱激發損耗。[Purcell 算符、熱因子與兩種 κ 參數](../../lib/zcu_tools/simulate/fluxonium/README.md#coherence--t1-與-purcell)見 Fluxonium 的公開 helper。[Purcell 驗證](../../tests/simulate/fluxonium/test_purcell.py)含弱耦合、零溫及有限溫的 matched-pair 案例。

**依據。** 使用者 2026-10-14 裁定保留原 bath 模型、改用雙向 equilibrium T1，並明定 linewidth 的單位。[Zhang et al. 附錄 G.5](https://arxiv.org/abs/2002.10653v1)的 G21、G22 給出這個方向分解；兩態 helper 不宣稱重現該文含高能態通道的完整 loss 曲線。
