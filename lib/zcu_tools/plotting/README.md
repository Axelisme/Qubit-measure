# `zcu_tools.plotting`

**讀者：** framework-dev。建立具名 Matplotlib 圖，在指定 owner 更新、保存和釋放呈現。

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

用 [`figures.FigureCollection`](figures.py) 管理一批原生 Figure，不接呈現 host。用 `adopt(name, figure)` 登記既有圖。同名同物件可重複登記；同名不同圖、同圖多名或跨存活 owner 接管都拒絕。登記表不延長集合的生命週期。`seal()` 固定成員，不凍結 artist、不關 canvas，也不是操作成功的訊號。

`subplots(2, 2, num="fit")` 接受 Matplotlib 的列數、欄數、sharing 與 layout 參數，回原生 Figure 和 Axes，保留 scalar 或 array shape。`num` 是集合內唯一字串，重名拋 `ValueError`。省略時依建立次序取下一個未用的 `figure_N`。新圖使用 Agg，不登記 pyplot manager，也不切換全域 backend。

## 預設外觀

`zcu_tools.plotting.DEFAULT_STYLE` 指向套件內的 `experiment.mplstyle`。`gui.runtime`、Notebook 的 `NotebookPlotHost` 和離線 probe 在建圖前呼叫 `matplotlib.style.use(DEFAULT_STYLE)`。它設定後續新圖的字級、格線和 tight layout，不設定 `savefig.*` 或 backend，不登記 manager，也不改既有 artists。直接建立 `FigureCollection` 或 `Plots` 不套用樣式。

覆寫單一 artist 用原生參數，例如 `ax.set_xlabel("Frequency (MHz)", fontsize=16)`。覆寫一組新圖時，在入口初始化後用 `with plt.style.context({"axes.grid": False})` 包住建圖。若要隔離全域 rcParams，把入口和繪圖都包進 `matplotlib.rc_context()`。

## 操作與呈現

[`plots.Plots`](plots.py) 為一個繪圖 operation 管理具名 Figure。[`PlotHost`](plots.py) 同步在自己的 owner 執行 callback，也負責 present、refresh、release。Shared plotting 不 import Qt 或 lab。GUI 注入 [`gui.plotting.explicit.QtPlotHost`](../gui/plotting/README.md)，Notebook 注入自己的 host。`NonPresentingHost` 直接執行 callback，不開視窗或安排繪製，仍可改 artists 或保存圖。

`Plots.subplots` 建圖不呈現。`fig.show()` 由 `presentation.FigureShowManager` 經 host 同步呈現，同一圖重複呼叫不重建 view。Qt canvas 或 Notebook ipympl manager 替換後，它仍指向同一個 operation。用 `NonPresentingHost` 時，操作完成前呼叫 show 不呈現任何圖。這條路徑不用 `plt.show()`，未 show 的圖可留到 [`finish(present=True)`](#完成與保留)。

`Plots.save(name, path, *, figsize=(6.4, 4.8), dpi=100)` 在 host owner 保存，不沿用 GUI canvas 尺寸。預設 PNG 是 640×480，可為多面板明設較大的 figsize。它沿用現有 layout engine，沒有 engine 時用 tight layout。成功或失敗都會還原顯示尺寸、layout 和 axes 位置。保存不 refresh，finish 前後都可呼叫。

## 原生 matplotlib 更新

用 [`@plots.on_plot_thread`](plots.py) 裝飾接受單一 payload 的函式。呼叫時先驗 lifetime，再 deepcopy payload，然後在 host owner 執行本體。回傳 changed artists 的 iterable，也可包含 Figure。框架驗證所有回傳的 artist 屬於這個 `Plots`，並對已呈現的根圖去重 refresh。

- 回傳 `None` 拋 `TypeError`；回傳外來圖拋 `ValueError`，即使外來圖還沒呈現也一樣。空 iterable 不 refresh；同時回傳已呈現與未呈現的圖時，只刷新已呈現者。
- deepcopy、本體與 host 的例外傳給呼叫端。本體失敗不 refresh，也不回滾已修改的 artists。Finish 或 release 之後呼叫拋 `RuntimeError`。
- 即時與一次性更新都經同一入口，顯示後的改動一律走這裡。Show 前的修改只留在 artists，不 present、不 refresh、不載入 backend。稍後 `fig.show()` 或 `finish(present=True)` 會顯示最新內容。
- Decorator 不登記或占用 axes。本體只應修改其回傳 artists 所屬的圖。

Lab 的 [`live_line(ax)`、`live_errorbar(ax)`、`live_heatmap(ax)` 和 `live_scatter(ax)`](../../../zcu_lab/v2/README.md#即時圖工具) 是選用的 artist 工具。`set(...)` 回傳 changed artists，可直接從裝飾後的本體回傳。這些工具不切執行緒，不 refresh、不 present，也不檢查 axes 使用權。

## 完成與保留

先停 producer，再呼叫 `Plots.finish()`。它固定集合成員，最後刷新 live 圖，並呈現尚未 show 的一般圖。失敗時可用 `finish(present=False)` 留下診斷圖，但不呈現尚未 show 的圖。回傳的 [`figures.NamedFigures`](figures.py) 只有具名 Mapping 介面，保留原生圖與登記 owner。

呈現 owner 另持有 `Plots`，並以 `release()` 釋放 presentation，不銷毀保留的圖。它逐圖嘗試、彙整失敗；失敗項目可重試。Host 恢復帶框架 manager 的 Agg canvas，manager 解除對原 `Plots` 的引用。Finish 後 `fig.show()` 在 release 前後都會拋 `RuntimeError`。另一個 host 可呼叫自己的 `present(figure)` 顯示保留的圖，但不會恢復原 operation 的 show。

`Plots.fork()` 建立使用同一 host 的獨立通用 `Plots`，不共享名稱、更新、finish 或 release。

## 格式與診斷圖的 owner

- [`zcu_lab.v2` 即時圖工具](../../../zcu_lab/v2/README.md#即時圖工具) 擁有線圖、誤差棒、均勻／非均勻熱圖和 scatter 的即時格式。Framework 與 lab 的分工見 [ADR-0072〈即時圖工具與機制〉](../../../docs/adr/0072-module-boundaries.md#即時圖工具與機制)；Qt 呈現見 [ADR-0092〈繪圖與限制〉](../../../docs/adr/0092-experiment-figure-presentation.md#繪圖與限制)。
- `zcu_lab.v2.singleshot` 擁有 Singleshot 專用分類圖。Joint-fit 診斷在 [Amp Rabi core](../../../zcu_lab/v2/singleshot/amp_rabi/core.py) 與 [Len Rabi core](../../../zcu_lab/v2/singleshot/len_rabi/core.py)；GE histogram 見 [`experiment` 的 GE 模型診斷](../experiment/README.md#ge-模型診斷)。
- [`plotting.fluxdep`](fluxdep/README.md) 擁有 Notebook 與 GUI 共用的搜尋、頻譜與選點圖。它的私有非均勻背景 renderer 不依賴 lab 的 artist 工具。

獨立 liveplot plotter／backend、reference marker 與動畫錄影已退休。
