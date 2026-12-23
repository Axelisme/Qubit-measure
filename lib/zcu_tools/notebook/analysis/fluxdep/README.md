**讀者：** lab-author、framework-dev。在 Notebook 對齊、選點、擬合並檢查磁通頻譜。

# Notebook fluxdep

從[磁通頻譜擬合 Notebook](../../../../../notebook_md/analysis/fluxdep_fit.md)開始。資料前處理、選點和搜尋的數值契約在 [analysis.fluxdep](../../../analysis/fluxdep/README.md)。Notebook 負責工作步驟、widget 與人工確認，不建立 Measure session。[ADR-0072〈分析 app 的輸出與寫回〉](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的輸出與寫回)說明數值、前端與持久寫入的分工。

## 互動式工具

先在 Notebook 執行 `%matplotlib widget` 選用 ipympl。輸入譜以裝置值為列、GHz 頻率為欄。完成後呼叫對應 getter 取資料。

| 入口 | 何時用 | 回傳值 |
| --- | --- | --- |
| [`InteractiveLines`](interactive/find_line.py) | 拖曳紅色 half、藍色 integer 線，或按自動對齊。重合時拒絕提交但可繼續編輯。One-tone 譜傳 `onetone=True`。**Align on** 的選項見 [Auto Align 的訊號與判斷](../../../analysis/fluxdep/README.md#auto-align-的訊號與判斷)。 | `get_positions()` 給原裝置單位的兩線位置。 |
| [`InteractiveOneTone`](onetone.py) | 在 one-tone 的頻率切面按 prominence 選 dip，調 threshold。 | `get_positions()` 給原生裝置值與 GHz。 |
| [`InteractiveFindPoints`](interactive/find_point.py) | 採用自動起點，再用單譜筆刷覆核。 | `get_positions()` 給依裝置值排序的點，頻率用 GHz。 |
| [`InteractiveSelector`](interactive/point_select.py) | 對至少一張已對齊的 `SpectrumResult` 譜篩點。沒有點仍可看譜和編輯選區。 | `get_positions()` 給 `(fluxs, freqs, mask)`，允許空陣列；`get_cur_selected()` 只給 mask。 |

Threshold、Brush Width、Min distance 的數字輸入須有限且非負。座標和選區的運算規則見 [Alignment and point pickers](../../../analysis/fluxdep/README.md#alignment-and-point-pickers)。設定工作檔見 [spectrums v3](../../../analysis/fluxdep/README.md#checkpoints)。

### TwoTone 自動起點

Notebook 用和 GUI 相同的[偵測器](../../../analysis/fluxdep/twotone/README.md#兩個來源與門檻)。輸入等距 GHz 與複數 IQ；`params` 省略即採偵測器預設。要自訂 `source2.smoothing_sigma_mhz` 等數值，傳 [`TwoToneDetectorParams`](../../../analysis/fluxdep/twotone/detect.py)。

```python fragment
from zcu_tools.notebook.analysis.fluxdep import InteractiveFindPoints

picker = InteractiveFindPoints(signals, dev_values, freqs_ghz)
# Review the points and press Finish before reading the selection.
point_devs, point_freqs_ghz = picker.get_positions()
```

兩個來源用不同點色。查底圖與灰階範圍，見 [TwoTone 顯示選項](../../../plotting/fluxdep/README.md#twotone-顯示選項)。兩個 NFA 格填的是指數 x，實際 NFA 為 10⁻ˣ；降低 x 會放寬門檻，沒有檢定格的來源會停用該欄位。筆刷初始 Erase，可切換 Select 刷回。Brush Width 是相對於兩軸全譜跨度的半徑，最小值為 0.0001。Perform on All 對整張譜套用目前操作。改 NFA 不重設選區。

## 能譜搜尋與微調

Notebook 選點工具仍有 Min distance，GUI 的 Filter 沒有；Search [依 trace 間距加權](../../../analysis/fluxdep/search.md#refine-a-starting-estimate)，不需要先抽稀。

1. [`search_in_database`](fitting.py) 接收 `spectrum_points(spectrums, selected)` 整理的每譜選點、資料庫路徑、躍遷和 `EJb/ECb/ELb`（GHz）。回傳微調後的 `(params, fig)`；預設將診斷圖以 PNG 顯示，`plot=False` 則不畫圖。`n_jobs=-1` 使用所有 Numba 執行緒。目標函數、候選尺度與中斷條件見[共用搜尋契約](../../../analysis/fluxdep/search.md#database-search)。
2. 用 `spectrum_points(spectrums, selected)` 保留所選點的譜別與掃描範圍。把結果、初始 `(EJ, EC, EL)`、躍遷和 GHz bounds 交給 [`fit_spectrum`](fitting.py)。這個入口供已有接近預期解的自訂初值時使用；資料庫搜尋已做微調，不必再呼叫一次。`fit_spectrum` 用[分析庫的計分與微調](../../../analysis/fluxdep/search.md#refine-a-starting-estimate)，只回傳參數。檢視擬合線與觀測，再決定是否接受。

[共用診斷圖](../../../plotting/fluxdep/README.md#search-diagnostics)可用來判斷初值對哪些點有系統偏差。`processing.py` 是[數值前處理](../../../analysis/fluxdep/processing.py)的 re-export；不另外定義 wavelet 平滑、mirror loss 或稀疏化規則。

## 可視化工具

[`FreqFluxDependVisualizer`](utils.py) 建 Plotly 圖，可疊加背景、模擬躍遷、散點和參考頻率。`plot_sample_points` 接收 record reader 的 DataFrame 與明示的 `device_name`，以 `freq_mhz` 轉 GHz，不讀檔或補舊欄位名。必須能按 [RecordTable 的作者 flux 換算](../../../resources/record_table/README.md#作者-flux-換算) 解析座標；若要用 fallback，提供單一儀器、與該列原生單位相同的 `FluxFrame`。無法解析的列不畫成猜測出的座標。

## 資料庫產生：`scripts/generate_fluxonium_sample.py`

[腳本入口](../../../../../scripts/README.md#資料作業)說明寫入與資源成本，`--help` 列範圍、網格和輸出選項。[取樣函式與 HDF5 writer](../../../../../scripts/generate_fluxonium_sample.py) 定義這四個欄位：

| 欄位 | 形狀與意思 |
| --- | --- |
| `fluxs` | `(N_flux,)`，normalized flux。 |
| `params` | `(N_sample, 3)`，`(EJ, EC, EL)` 的取樣方向，搜尋再沿方向縮放。 |
| `energies` | `(N_sample, N_flux, N_level)`，預先計算的能譜，GHz。 |
| `Ebounds` | `(3, 2)`，依序是 `EJb`、`ECb`、`ELb` 的 GHz 範圍。 |

`--dry-run` 寫入隨機能量，只供驗證檔案結構，不得用作擬合資料庫。
