**讀者：** framework-dev。將原生 Matplotlib 圖接到 Qt，掌握重畫和釋放畫布的時機。

# GUI plotting

## Figures 與 presentation

在 Qt owner thread 建立 [`FigureContainer`](container.py) 與 [`QtPlotHost`](explicit.py)，將 host 交給操作的 `Plots`。如何建具名圖、何時 `show()`、`finish()` 或 `release()`，見 [Plots 的操作與呈現](../../plotting/README.md#操作與呈現)和[完成與保留](../../plotting/README.md#完成與保留)。

容器可保留多張 Figure。再次呈現已掛載的圖會選中原 canvas，不再建立一張。搬到別的容器時，容器介面會重用相容的 Qt canvas；型別不相容時，host 在 Qt thread 釋放舊 canvas。[`host.py`](host.py) 經容器介面維護以 Figure 為弱鍵的登記，不讀 layout。App 決定是否接受圖、如何保存及視窗 geometry。Clear 移除動態 canvas 和登記，不清原生圖。Host 的 release 也會取消待重畫的工作，圖改接 Agg，仍可編輯或 `savefig()`。

要從原生 Figure 輸出 PNG 而非擷取 widget 像素，呼叫 [`figure_export.render_figure_png`](figure_export.py)。Caller 先獨占 rendering slot。預設使用固定 geometry，也可傳英寸座標的 `bbox_inches`。成功或失敗都恢復原 Figure 尺寸，不轉移 canvas 或登記 pyplot Figure。

## Thread 與 rendering 邊界

QtPlotHost 以 50 ms 間隔合併 redraw，不合併 artist 更新。Final refresh 同步畫最新內容。Worker 如何把已顯示圖的修改交給 owner，見 [Plots 的原生 Matplotlib 更新](../../plotting/README.md#原生-matplotlib-更新)。互動 widget 也可在 GUI thread 自持 `FigureCanvasQTAgg`。

Package 延遲載入 Qt 與 Matplotlib 匯出。[GUI runtime](../README.md#process-runtime-runtimepy)在建立 QApplication 後初始化 rendering，不切換全程序的 backend。Mathtext lock 與 prewarm 保護字型解析，不保證其他 Matplotlib 操作可在多個 thread 執行。

[ADR-0072〈即時圖工具與機制〉](../../../../docs/adr/0072-module-boundaries.md#即時圖工具與機制)界定 lab 的 artist callbacks 與 framework host。[ADR-0092〈圖形產物與呈現〉](../../../../docs/adr/0092-experiment-figure-presentation.md#圖形產物與呈現)定義圖的所有權及保存邊界。[ADR-0067〈繪圖與限制〉](../../../../docs/adr/0067-gui-application.md#繪圖與限制)連到 GUI 畫布和更新契約。
