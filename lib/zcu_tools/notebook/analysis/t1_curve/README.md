**讀者：** lab-author、framework-dev。擬合 fluxonium 的 T1 對 flux 曲線，並判斷損耗參數是否可保存。

# T1 曲線分析

[T1 曲線 Notebook](../../../../../notebook_md/analysis/T1_curve.md) 從 GUI 匯出的檔和樣本紀錄開始，依序篩點、比較單機制、綜合擬合並存檔。每個樣本的溫度已知時，用[逐點溫度的 Notebook](../../../../../notebook_md/analysis/T1_curve_dynamicT.md)。物理單位、pair／manifold 的使用分界及 Purcell 定義見 [ADR-0071](../../../../../docs/adr/0071-coherence-units.md)。

## 輸入

| 輸入 | 內容 |
| --- | --- |
| `samples` | 一列一筆量測的 DataFrame，必有 `flux`（Φ0）和 `t1_us`，可有 `t1_err_us`、`freq_mhz`，見[樣本欄名](../../../resources/record_table/README.md#樣本欄名)。缺 `flux` 或 `t1_us` 不是正數的列會報錯並列出列號，先補值或刪掉。 |
| `params` | `(EJ, EC, EL)`，GHz。 |
| `purcell` | [`Resonator`](../fit_tools/noise_fit.py) 字典：`bare_rf`、`g`、`kappa`，GHz。`kappa` 是 linewidth κ/(2π)，`0.001` 表示 1 MHz，不是 decay rate κ。可另給諧振腔的 `Temp`（K），省略時沿用 qubit 溫度。 |
| `Temp` | K。一個數字，或每列一個值；後者要在 `purcell` 裡另給 `Temp`。 |

篩點由作者用 pandas 寫。要排除 Readout-chain T1 樣本中掃描無法解析的新點，見[存檔格式紀錄的篩點方式](../../../../../docs/storage-format-history/2026-12-17-readout-chain-t1-standard-error.md)。

## 函式

| 要做的事 | 函式 |
| --- | --- |
| 估 Purcell 容許的最高溫度 | [`purcell_Temp_limit`](analysis.py) 要求每一點的 Purcell T1 都不低於量到的 T1，所以只給上限。 |
| 看單一機制能否解釋資料 | [`probe_t1`](analysis.py) 逐點反解 `Q_cap`、`Q_ind` 或 `x_qp`，有 `purcell` 時先扣掉它的 rate。不知道溫度時，先用 [`search_probe_Temp`](analysis.py) 找讓 Q 最一致的溫度。[`spread`](analysis.py) 把結果整理成中心值和 ±2σ，可當綜合擬合的初值。 |
| 綜合擬合 | [`fit_t1`](analysis.py) 只納入 `init` 列出的機制，對 log T1 做最小平方。回傳 [`NoiseFit`](../fit_tools/noise_fit.py)。 |
| 算模型曲線 | [`t1_curves`](analysis.py) 回傳總 T1、各機制單獨的 T1、Purcell 和次模佔比，時間用 µs。 |
| 畫圖 | [`plot_t1`、`plot_probe`、`plot_probe_dipole`](plots.py) 的 T1 軸用 ns，回傳 `(Figure, Axes)`，由呼叫端存檔。 |

`fit.success` 只表示 optimizer 正常終止。採用結果前，還要看 `at_bounds`、`stderr`、`reduced_chi2`、逐點殘差 `fit.table`，以及[辨識診斷](../fit_tools/README.md#identifiability-diagnostics)。`stderr` 是 `None` 表示樣本約束不了該參數。

Purcell 用雙向 0↔1 thermal average 的總率，不是單向 escape lifetime，也不含高態 leakage。[Purcell 模型與 κ 的轉換](../../../../../docs/adr/0071-coherence-units.md#purcell-的-linewidth-與雙向時間)有適用條件。

## Manifold forward 與非單指數診斷

[`predict_manifold_t1`](forward.py) 用 0↔1 π pulse 交換 Gibbs 布居，以 `1-p0(t)` 的最大**帶符號**振幅模態的衰減率倒數定義 T1，不在量測 delay 窗內另擬單指數。[ADR-0071〈Pair lifetime 與 manifold model T1〉](../../../../../docs/adr/0071-coherence-units.md#pair-lifetime-與-manifold-model-t1) 說明為何不提供 pair forward。Combined intrinsic curve 先加各通道的 directional rates、再選模，不能把逐機制曲線的倒數相加重建；Purcell 等額外通道在選模後加 rate，不改 intrinsic 次模佔比。

`secondary_fractions` 回傳帶符號的 `a2/(a1+a2)`，不取絕對值或裁切；只有一個模時是 0。模型曲線上佔比大於 0.1 的位置，`plot_t1` 會圈出；落在那裡的樣本仍參與擬合。某個 flux 沒有衰減模時會報錯。

Pointwise Q 是 pair 反解，須與 Γ12/Γ10（1→2 相對 1→0 的 directional rate ratio）一起判讀，不能當作 manifold fit 的觀測參數。`Q_qp = 1/x_qp`，將它當成 x_qp 會反轉尺度。20 mK 仍不能保證全 flux 範圍等價。[低溫比較原紀錄](https://github.com/Axelisme/Qubit-measure/blob/45602762ada924dd1fa8b36c7e64d8218a3bd549/lib/zcu_tools/notebook/analysis/t1_curve/README.md#manifold-forward-與非單指數診斷)以次模佔比與 Γ12/Γ10 均低於 1% 選固定子集來核對曲線，不以曲線誤差小於 1% 證明三個 loss 參數等價。

## 既有 fit 的單位審核

若用了外乘 2π 的 forward T1 或缺少 rate 轉換的 pointwise spectrum，先核對產生 fit 的 helper 或重擬；兩個偏差可能抵消，吻合曲線也不能證明單位對。[ADR-0071〈共用單位契約〉](../../../../../docs/adr/0071-coherence-units.md#共用單位契約)說明如何辨認有問題的比例與為何不批次遷移既有結果。這不改 measured T1。

| Pointwise 工具 | 操作子與注意事項 |
| --- | --- |
| [`Qcap`](Qcap.py) | 電荷矩陣元，`Q_cap = T1 × dipole`。 |
| [`Qind`](Qind.py) | 相位矩陣元，`Q_ind = T1 × dipole`。 |
| [`Qqp`](Qqp.py) | 用 `calc_qp_oper` 求 `sin(φ/2)` 矩陣元。Flux 在 Hamiltonian 的 cosine 項，此工具做 `φ → φ + 2π·flux` 平移；不能直接拿電荷或相位矩陣元代用。 |
