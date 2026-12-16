# `zcu_tools.plotting.fluxdep`

**讀者：** framework-dev。用分析結果建立可保存的 Matplotlib 圖，或在 Qt 與 Notebook 共用 renderer。

## 快速開始：把已發布的譜畫成圖

用 [`make_spectrum_figure`](#picker-and-spectrum-renderers) 畫原始譜。以下用一張小型 TwoTone 譜，不需要 GUI、對齊結果或取點。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from zcu_tools.plotting.fluxdep.spectrum import make_spectrum_figure

raw = {
    "dev_values": np.array([0.0, 1.0]),
    "fluxs": np.array([0.0, 0.5]),
    "freqs": np.array([4.0, 5.0]),
    "signals": np.array([[1 + 0j, 2 + 0j], [3 + 0j, 4 + 0j]]),
}
empty = np.empty(0)
points = {"dev_values": empty, "freqs": empty}
figure = make_spectrum_figure(raw, points, alignment=None, onetone=False)
with TemporaryDirectory() as directory:
    figure.savefig(Path(directory) / "spectrum.png")
```

## Figure 與 owner

這個 package 將既有分析資料畫成 Figure，不提交數值狀態。獨立 builder 回傳 Agg Figure，不登記 pyplot manager 或開視窗。接收 Figure 的 renderer 保留該圖的 canvas。呼叫端負責命名、呈現、保存及釋放。見 [ADR-0072〈模組定位〉](../../../../docs/adr/0072-module-boundaries.md#模組定位) 與 [`plotting.Plots`](../README.md#操作與呈現)。

Qt canvas attachment、backend 選擇、`analysis.fluxdep.line_picker.TwoLinePicker` 的互動手勢與分析狀態不屬於本 package。匯入根 package `zcu_tools.plotting` 不會載入此處的 renderer。

## Search diagnostics

[`make_search_diagnostic_figure(result)`](search_diagnostic.py) 從 `zcu_tools.plotting.fluxdep` 匯入。它接收已完成的 [`DatabaseSearchResult`](../../analysis/fluxdep/README.md#database-search)，回傳原生 Agg `Figure`。圖上對照觀測與預測頻率，並逐參數畫出有 scale 的組合及其距離。剪枝組合的距離下界只影響 y 軸範圍，不畫成點。Constrained layout 在每次 draw 依當下 canvas 排版，使 Qt resize 後標題及各子圖的軸標籤不擠進鄰圖。

Builder 不接受 fit、不保存圖。GUI 將圖以名稱登記到自己的 `Plots`；Notebook 用 `display` 呈現一般 Figure。

## Fit overlay

[`fit.render_fit_figure`](fit.py) 清空呼叫端提供的 Figure，再畫對齊的 `Mapping[str, SpectrumResult]`、預算能譜的模型線與採樣點。呼叫端擁有 canvas，可用 `savefig` 保存。傳 `device_axis` 指定哪張譜的校準用於上方裝置軸；省略就不畫。用 `attribution` 傳入同序的搜尋結果，讓歸因點和模型線共用顏色。參數與回傳型別見[腳本 J5](../../analysis/fluxdep/README.md#j5-inspect-the-fit)，可選參數與錯誤見 docstring。

同一模組的 `FitDisplay` 只指定顯示範圍、參考頻率線或顯示的 transitions，不改搜尋結果。`derive_auto_limits` 用背景、點和參考頻率線估計範圍；`plot_spectrum_backgrounds` 和 `plot_model_lines` 在呼叫端的 Axes 畫共用圖層。只顯示部分躍遷時，用完整 transitions 定義模型線顏色，選擇不影響 fit 的歸因。

## Picker and spectrum renderers

| 要畫的資料 | 從 `zcu_tools.plotting.fluxdep` 下匯入 | 契約 |
| --- | --- | --- |
| 已接受的對齊 | [`pick.make_flux_pick_figure(inputs, state, *, onetone=False)`](pick.py) | 重用 `TwoLinePicker` 繪製，建立獨立 Agg Figure，不建立 widget，也不登記或接管 Figure。`onetone=True` 使用 OneTone 取點背景。數值驗證留給 analysis。 |
| OneTone 峰值 | [`onetone.OneTonePickPlot`、`onetone.make_onetone_pick_figure`](onetone.py) | 在 device/GHz 與正規化振幅面板畫譜與已選峰值，不畫半整數／整數參考線。Qt view 與獨立 Agg builder 共用版面及 artists，不提交 threshold 或 selection。 |
| TwoTone 取點 | [`twotone.TwoTonePickPlot`、`twotone.make_twotone_pick_figure`](twotone.py) | Qt、Notebook 與獨立 builder 共用 renderer，用 `TwoTonePickView` 畫原生 device/GHz 座標的目前點與選區。Builder 計算 projection 並建立獨立 Agg Figure。 |
| 跨譜篩選 | [`cross_selection.CrossSelectionPlot`、`cross_selection.make_cross_selection_figure`](cross_selection.py) | 用共用 renderer 畫校準後的 flux/GHz cloud。保留／剔除點和索引差量來自目前選區的投影，筆刷帶採目前各譜共用的座標範圍。Builder 回獨立 Agg Figure。 |
| 已發布的原始譜 | [`spectrum.make_spectrum_figure`](spectrum.py) | 在原生 device/GHz 座標畫譜，可加上已提交的半整數／整數線與取樣點。OneTone 畫 dip 深度，TwoTone 畫 `\|signals\|`。回獨立 Agg Figure，不開互動 session。 |

`pick.configure_flux_pick_axes(figure)` 提供 Qt preview 和獨立輸出的共用座標格線，不改狀態或 canvas 歸屬。各 builder 的輸入、參數與例外細節見連結中的 docstring。

OneTone preview、取點與頻譜圖的 dip 背景由 [`analysis.fluxdep.processing.onetone_background`](../../analysis/fluxdep/README.md#alignment-and-point-pickers) 計算。OneTone 與 TwoTone picker 共用本 package 私有的 sample-centered 背景 renderer。跨譜背景也依樣本中心排列。遞減或非均勻座標保留和 signal 的對應，不依賴 lab live 工具或獨立 liveplot backend。

TwoTone 用 `show_cursor(point, width, mode)` 在游標下畫筆刷圓。Erase 是半透明的紅色實心圓，Select 是藍色空心環，`point=None` 隱藏游標。半徑按兩軸的完整取樣範圍換算。用 `show_state(view, display, mask=...)` 可依暫時的選區畫已偵測的點，不更動已提交的 view。J3 用 `show_page(state, display, background, points)` 畫目前頁的部分結果，不需傳入完整偵測。更新保留目前的座標視窗。預設顯示標題與圖例（Notebook 和獨立 Figure）；Qt 的 J3 傳入 `annotated=False` 省略這兩項。
跨譜 renderer 用 [`BrushBand`](brush.py) 畫最近一次 stroke，也畫拖曳中的筆刷帶；每次更新都重排版面並折行。GUI 和唯讀圖的標題都用百分比顯示 Min distance，例如 `Min distance 25 %`。`CrossSelectionPlot.show_erased_area` 可用各譜的區域遮罩疊出擦除格點；格點中心沿當前的對齊轉為 flux。BrushBand 用同一條 compound path 包含每個頂點的圓及相鄰頂點間的帶，再以 nonzero rule 填滿一次。這個圖形用多邊形近似 [`analysis.fluxdep.stroke`](../../analysis/fluxdep/stroke.py) 以線段最近距離判斷的區域。

### TwoTone 顯示選項

[`TwoTonePickDisplay`](twotone.py) 的 `signal` 可選原始訊號幅值（`"mag"`）、處理後的 |z|（`"z"`，預設）或來源 2 的 S（`"S"`）。`twotone_background(inputs, kind, *, signal=None, scan=None)` 回傳繪圖使用的 (device, frequency) 數值。`"mag"` 不扣背景，也不需要偵測結果。`"z"` 需要 `signal`，`"S"` 需要 `scan`；缺少所需的結果時拋出 `ValueError`。S 在頻率兩端沒有數值的格子留白。

`default_background_range(inputs, detection, signal)` 提供灰階預設值。Mag 用第 1 至第 99 百分位。|z| 和 S 若沒有來源偵測結果，也可用 `background_range(values)` 取有限值的同一組百分位，不必算峰。已有來源偵測結果時，下限為門檻減一半突出度，上限為門檻。突出度不為正時，兩端都設為門檻，底圖只畫白與黑。門檻或突出度無法算出時使用 0–1。低於下限全白，下限是淺灰，上限是黑色。傳入 `value_range` 可指定上下限。

兩個來源的點可分開隱藏。`show_points=False` 隱藏所有點。`show_erased` 疊出擦除格子；`show_origin=False` 讓選區外的底圖留白。這些選項不更動分析狀態。

## Point and transition colors

[`plotting.fluxdep.palette`](palette.py) 為 Qt picker、preview 與 Notebook 共用 Okabe–Ito 色盤，讓有紅綠色覺障礙的讀者也能分辨。跨譜篩選用橘色畫保留點、灰色畫剔除點、藍色空心圓畫新增點、紅紫色叉號畫移除點。跨譜筆刷帶用天藍色。TwoTone 的來源點用偵測面板的色彩，來源 1 為橙色，來源 2 為藍色。

`transition_color(index)` 依編譯次序循環使用八色，使 J5 模型線與歸因點顏色一致。定線頁、對齊後的預覽及頻譜 PNG 分別用 [`analysis.fluxdep.line_picker`](../../analysis/fluxdep/line_picker.py) 的 `HALF_FLUX_COLOR`（紅）和 `INTEGER_FLUX_COLOR`（藍）。
