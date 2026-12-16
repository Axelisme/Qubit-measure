**讀者：** framework-dev。用已取得的譜或分析結果建立 Figure，選擇 Qt 或 Notebook 可共用的 renderer。

# `zcu_tools.plotting.fluxdep`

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

Renderer 從現成資料畫 Figure，不提交分析狀態。獨立 builder 回傳 Agg Figure，不開視窗或登記 pyplot manager；接收既有 Figure 的 renderer 不替換 canvas。Backend 與 Qt canvas attachment 由前端決定。Notebook 可直接顯示獨立 Figure；管理具名圖和操作期間的呈現時用 [`Plots`](../README.md#操作與呈現)。匯入 `zcu_tools.plotting` 不載入本 package 的 renderer。

分析狀態和取點計算另見 [analysis.fluxdep〈Alignment and point pickers〉](../../analysis/fluxdep/README.md#alignment-and-point-pickers)。跨模組分工見 [ADR-0072〈模組定位〉](../../../../docs/adr/0072-module-boundaries.md#模組定位)。

## Search diagnostics

從 `zcu_tools.plotting.fluxdep` 匯入 [`make_search_diagnostic_figure`](search_diagnostic.py)，傳入已完成的 [`DatabaseSearchResult`](../../analysis/fluxdep/README.md#database-search)，比較觀測與預測頻率，以及有 scale 的各組參數距離。剪枝下界只用於 y 軸範圍，不畫成點。Builder 不接受 fit 或保存圖。

## Fit overlay

[`fit.render_fit_figure`](fit.py) 清空所給 Figure，再畫對齊後的背景、模型線和採樣點。指定 `device_axis` 才畫上方裝置軸。`attribution` 讓歸因點和模型線使用同一 transition 的顏色；隱藏部分 transitions 不改顏色對應或搜尋結果。同檔的 `FitDisplay` 和 helper 規定顯示範圍與各圖層；用法見 [J5〈Inspect the fit〉](../../analysis/fluxdep/README.md#j5-inspect-the-fit)。

## Picker and spectrum renderers

| 要畫的資料 | 入口 | 呈現 |
| --- | --- | --- |
| 已接受的對齊 | [`pick.make_flux_pick_figure`](pick.py) | 沿用 `TwoLinePicker` 的版面；不建立 widget。 |
| OneTone 峰值 | [`onetone.OneTonePickPlot`、`make_onetone_pick_figure`](onetone.py) | 畫譜與峰，不畫半整數或整數參考線。 |
| TwoTone 取點 | [`twotone.TwoTonePickPlot`、`make_twotone_pick_figure`](twotone.py) | 在原生 device/GHz 座標畫目前點與選區，可畫部分結果。 |
| 跨譜篩選 | [`cross_selection.CrossSelectionPlot`、`make_cross_selection_figure`](cross_selection.py) | 用校準後的 flux/GHz 畫保留、剔除與選區的新增／移除點，另畫筆刷帶。 |
| 原始譜 | [`spectrum.make_spectrum_figure`](spectrum.py) | 可加已提交的線和採樣點；OneTone 畫 dip 深度，TwoTone 畫幅值。 |

背景按照樣本中心繪製，保留非均勻或遞減座標和 signal 的對應，不依賴 lab 的即時圖工具。OneTone 的 dip 數值由 [`analysis.fluxdep.processing.onetone_background`](../../analysis/fluxdep/README.md#alignment-and-point-pickers) 提供。跨譜的 [`BrushBand`](brush.py) 畫的是筆刷覆蓋區的近似，不替代 [stroke 的數值判斷](../../analysis/fluxdep/stroke.py)。

### TwoTone 顯示選項

[`TwoTonePickDisplay`](twotone.py) 可選原幅值 `"mag"`、預設的處理後 `"z"`，或來源 2 的 `"S"`。同檔的 `twotone_background` 列各模式的必填結果；`default_background_range` 和 `background_range` 說明如何從門檻和突出度或百分位設定灰階。可以指定 `value_range`，分開隱藏兩來源的點，或限制底圖到選區；都不提交選點或偵測狀態。筆刷與頁面更新的參數見 `TwoTonePickPlot`。

## Point and transition colors

[`palette`](palette.py) 定義跨譜新增、移除、保留和剔除點的 Okabe–Ito 顏色，以及模型線和歸因點共用的 `transition_color`。新增與移除點也用不同形狀，不只靠顏色區分。[Line picker 的常數](../../analysis/fluxdep/line_picker.py)定義半整數與整數參考線顏色。
