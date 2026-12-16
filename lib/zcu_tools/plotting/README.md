**讀者：** framework-dev。建立具名 Matplotlib 圖，在指定 owner 更新、保存和釋放呈現。

# `zcu_tools.plotting`

## 快速開始：只存圖，不開視窗

用 [`Plots` 與 `NonPresentingHost`](#操作與呈現) 建圖，用 [`on_plot_thread`](#原生-matplotlib-更新) 安裝一次更新，最後[保留 Figure](#完成與保留)。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from zcu_tools.plotting.plots import NonPresentingHost, Plots

plots = Plots(NonPresentingHost())
fig, ax = plots.subplots(num="fit")
(line,) = ax.plot([0, 1], [0, 0])

@plots.on_plot_thread
def update(values):
    line.set_ydata(values)
    return (line,)

update([1, 2])
figures = plots.finish(present=False)
with TemporaryDirectory() as directory:
    plots.save("fit", Path(directory) / "fit.png")
plots.release()
```

## 具名 Figure

[`FigureCollection`](figures.py) 以名稱管理原生 Figure，不接呈現 host。`subplots` 建立 Agg 圖，不登記 pyplot manager 或換全域 backend。`adopt` 接管既有圖；命名、跨 owner 衝突與 `seal` 的限制見 docstring。登記或 seal 不表示操作成功，見 [ADR-0092〈圖形產物與呈現〉](../../../docs/adr/0092-experiment-figure-presentation.md#圖形產物與呈現)。

## 預設外觀

[`DEFAULT_STYLE`](experiment.mplstyle) 設定新圖字級、格線和 tight layout，不設定 backend 或存檔樣式，也不改既有 artists。直接建 `Plots` 或 `FigureCollection` 不套用樣式。呼叫端用 Matplotlib style 設定新圖；局部覆寫用原生 artist 參數，限制作用範圍則用 style context 或 rc context。Notebook 的自動設定見 [Notebook〈圖的預設外觀〉](../notebook/README.md#圖的預設外觀)。

## 操作與呈現

[`Plots`、`PlotHost`](plots.py) 將繪圖 operation 的具名圖交給 host 呈現。Host 同步執行 callback，負責 present、refresh 和 release。`NonPresentingHost` 直接執行 callback，不開視窗或安排繪製。Qt 的排程見 [GUI plotting](../gui/plotting/README.md)。Notebook 的 host、widget backend 與換 manager 後的 show 轉送見 [Notebook〈共用責任與目前邊界〉](../notebook/README.md#共用責任與目前邊界)。

`Plots.subplots` 不呈現；需要立即顯示用 Figure 的 `show()`，不用 `plt.show()`。同圖重複 show 不重建 view。沒有 show 的圖可交給 `finish(present=True)`。用 `Plots.save` 保存時不沿用 GUI 尺寸；預設幾何和尺寸／layout 的還原行為見[存檔 docstring](plots.py)。

## 原生 matplotlib 更新

顯示後的改動經 [`@plots.on_plot_thread`](plots.py)。函式收一個 payload；呼叫時複製 payload，再到 host owner 執行。回傳這次改動的 artists 或 Figure 的 iterable。框架驗證歸屬，對已呈現的根圖去重刷新。空 iterable 不刷新；外來圖和 None 不合法。驗證與執行失敗的例外見 docstring，本體失敗不回滾已改的 artist。

Show 前的更新不開窗；稍後 show 會看到最新狀態。只修改回傳 artists 所屬的圖。Lab 需要線圖、熱圖和 scatter 的格式時，用 [`zcu_lab.v2` 即時圖工具](../../../zcu_lab/v2/README.md#即時圖工具)，分工見 [ADR-0072〈即時圖工具與機制〉](../../../docs/adr/0072-module-boundaries.md#即時圖工具與機制)。

## 完成與保留

先停 producer，再用 `Plots.finish()` 固定集合成員、最後刷新 live 圖並顯示尚未 show 的圖。失敗時用 `finish(present=False)` 保留圖，不呈現未 show 的圖。回傳 [`NamedFigures`](figures.py)，是原生圖的具名 Mapping，不是 host。

呈現 owner 以 `release()` 釋放 presentation，不銷毀保留的圖。失敗項目可以重試。Finish 後不能再更新或透過原 `fig.show()` 顯示；另一 host 可以顯示保留的圖。`fork()` 建立使用同一 host 的獨立 `Plots`，不共享名稱或生命週期。詳見 [`Plots` docstrings](plots.py)。

## 專用圖

- 頻譜、選點、搜尋和 fit overlay 用 [plotting.fluxdep](fluxdep/README.md)。
- 專用分類圖歸 `zcu_lab.v2.singleshot`。GE 模型診斷用 [experiment〈GE 模型診斷〉](../experiment/README.md#ge-模型診斷)；專用的 joint-fit 圖在 [Amp Rabi](../../../zcu_lab/v2/singleshot/amp_rabi/core.py) 與 [Len Rabi](../../../zcu_lab/v2/singleshot/len_rabi/core.py)。
