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

從 `zcu_tools.plotting.fluxdep` 匯入 [`make_search_diagnostic_figure`](search_diagnostic.py)，傳入已完成的 [`DatabaseSearchResult`](../../analysis/fluxdep/search.md#database-search)，左圖分開畫被解釋與未被解釋的點，並畫出最近的預測頻率供比對。右圖以 Φ₀ 畫各組粗搜的分數，星號標出微調後的第一名。Builder 只建圖，不修改或保存結果。

## Fit overlay

要在呼叫端的 Figure 重畫 fit，選 [`fit.render_fit_figure`](fit.py)。傳入搜尋結果可讓被解釋的點跟隨躍遷線的顏色，未被解釋的點是灰色空心圈。未提供逐點歸屬時用單一顏色。同檔的 `FitDisplay` 設定顯示範圍與 transitions；不改搜尋結果。完整呼叫見 [J5〈Inspect the fit〉](../../analysis/fluxdep/guide.md#j5-inspect-the-fit)。

## Picker and spectrum renderers

| 要畫的資料 | 入口 | 呈現 |
| --- | --- | --- |
| 已接受的對齊 | [`pick.make_flux_pick_figure`](pick.py) | 沿用 `TwoLinePicker` 的版面；不建立 widget。 |
| OneTone 峰值 | [`onetone.OneTonePickPlot`、`make_onetone_pick_figure`](onetone.py) | 畫譜與峰，不畫半整數或整數參考線。 |
| TwoTone 取點 | [`twotone.TwoTonePickPlot`、`make_twotone_pick_figure`](twotone.py) | 在原生 device/GHz 座標畫目前點與選區，可畫部分結果。 |
| 跨譜篩選 | [`cross_selection.CrossSelectionPlot`](cross_selection.py) | 在校準後的 flux/GHz 座標疊合選取的背景與擦除格。保留點、擦除點、筆刷圓及高光框是獨立的動態圖層。 |
| 原始譜 | [`spectrum.make_spectrum_figure`](spectrum.py) | 可加已提交的線和採樣點；OneTone 畫 dip 深度，TwoTone 畫幅值。 |

背景按照樣本中心繪製，保留非均勻或遞減座標和 signal 的對應，不依賴 lab 的即時圖工具。OneTone 的 dip 數值由 [`analysis.fluxdep.processing.onetone_background`](../../analysis/fluxdep/README.md#alignment-and-point-pickers) 提供。Sample 和 Filter 共用[筆刷圓樣式](brush.py)，選區由 [stroke 的數值判斷](../../analysis/fluxdep/stroke.py)決定。

`CrossSelectionPlot.show_spectra` 依譜名控制靜態與動態圖層的可見性；呼叫後重畫完整圖。`CrossSelectionPlot.highlight` 只變更動態圖層，前端可用 `dynamic_artists` 局部更新。顯示設定由 [Filter 的譜清單](../../gui/app/fluxdep/ui/README.md#譜的清單)提供，不修改選區。

### TwoTone 顯示選項

[`TwoTonePickDisplay`](twotone.py) 用於選背景、灰階和點的可見性，不提交選點或偵測狀態。模式的必要輸入見 `twotone_background`；預設範圍見 `default_background_range` 和 `background_range`。筆刷與頁面更新見 `TwoTonePickPlot`。在 Notebook 選點時，查 [Fluxdep 互動式工具](../../notebook/analysis/fluxdep/README.md#互動式工具)。接到 Qt 時，查 [TwoTone 編輯器如何分開調背景和點](../../gui/app/fluxdep/ui/twotone.md#分開調背景和點)。

## Point and transition colors

[`palette`](palette.py) 定義保留與剔除點的顏色，以及模型線和歸因點共用的 `transition_color`。[Line picker 的常數](../../analysis/fluxdep/line_picker.py)定義半整數與整數參考線顏色。
