**讀者：** lab-author、framework-dev。從 echo T2 與 T1 估計 flux noise 及 readout photon noise。

# T2 曲線分析

[T2 曲線 Notebook](../../../../../notebook_md/analysis/T2_curve.md) 從 GUI 匯出的檔和樣本紀錄開始，依序配對 T1 和 T2、比較單機制、綜合擬合並畫各機制的上限。沒有 dispersive 檔時不納入 photon noise；沒有 T1 結果檔時用實測 T1 內插畫 2·T1 線。物理單位見 [ADR-0071](../../../../../docs/adr/0071-coherence-units.md)，Notebook 與模擬計算分工見 [ADR-0072〈模組定位〉](../../../../../docs/adr/0072-module-boundaries.md#模組定位)。

## 輸入

| 輸入 | 內容 |
| --- | --- |
| `samples` | 一列一個 flux 的 DataFrame，必有 `flux`（Φ0）、`t1_us` 和 `t2e_us`，可有 `t1_err_us`、`t2e_err_us`，見[樣本欄名](../../../resources/record_table/README.md#樣本欄名)。缺任何一個必要值的列會報錯並列出列號。 |
| `params` | `(EJ, EC, EL)`，GHz。 |
| `resonator` | [`Resonator`](../fit_tools/noise_fit.py) 字典：`bare_rf`、`g`、`kappa`，GHz。`kappa` 是 linewidth κ/(2π)。只有納入 `n_th` 時需要，和 T1 的 `purcell` 是同一個 dict。 |

機制用參數名指定：`A_phi` 是 1/f flux noise，單位 Φ0/√Hz；`n_th` 是諧振腔的殘餘光子數。

## 函式

| 要做的事 | 函式 |
| --- | --- |
| 配對 T1 和 T2 | [`pair_t1_t2`](analysis.py) 保留每一列同時有 T1 和 T2 的樣本，單次 Run 則用磁通配對。 |
| 看單一機制能否解釋資料 | [`probe_t2`](analysis.py) 算出每個樣本單獨需要的 `A_phi` 或 `n_th`。`known` 先扣掉另一項已知的量。 |
| 綜合擬合 | [`fit_t2`](analysis.py) 只納入 `init` 列出的機制，回傳 [`NoiseFit`](../fit_tools/noise_fit.py)。`t2e_us` 達到 2·`t1_us` 的列沒有可擬合的退相，會報錯。 |
| 算純退相速率 | [`t2_rates`](analysis.py) 每個機制一欄，1/µs。[兩種 rate 的公式](../../../simulate/dephasing.py)不含 T1。Photon rate 的 χ 是 qubit 在 0 和 1 時諧振頻率的完整差，不是半差。 |
| 算 T2 上限 | [`t2_curves`](analysis.py) 回傳總 T2、2·T1 和各機制的上限，µs。 |
| 畫圖 | [`plot_t2`、`plot_t2_probe`、`plot_t2_probe_flux`、`plot_t2_photon_limit`](plots.py) 回傳 `(Figure, Axes)`，由呼叫端存檔。 |

擬合對象是 `Γφ = 1/T2 - 1/(2·T1)`，兩個時間都用實測值，不用 T1 模型。圖上的 2·T1 線只供比較，不影響擬合。

離開 half flux 後，flux noise 容易被算成 photon noise，所以 `n_th` 的初值取 `probe_t2` 的最小值，不取平均或單機制擬合。採用結果前要看的欄位和 [T1](../t1_curve/README.md#函式) 相同。
