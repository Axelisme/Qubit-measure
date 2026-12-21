**讀者：** framework-dev。將原生 Matplotlib 圖接到 Qt，掌握重畫和釋放畫布的時機。

# GUI plotting

## Figures 與 presentation

在 Qt owner thread 建立 [`FigureContainer`](container.py) 與 [`QtPlotHost`](explicit.py)，將 host 交給操作的 `Plots`。如何建具名圖、何時 `show()`、`finish()` 或 `release()`，見 [Plots 的操作與呈現](../../plotting/README.md#操作與呈現)和[完成與保留](../../plotting/README.md#完成與保留)。

容器可保留多張 Figure。再次呈現已掛載的圖會選中原 canvas，不再建立一張。`QtPlotHost.present()` 拒絕另一容器仍持有的圖；要換 host，先從原 host `release()` 再呈現。只有底層 attach 可以移接仍掛載的相容 Qt canvas；型別不相容時在 Qt thread 釋放舊 canvas。[`host.py`](host.py) 經容器介面維護以 Figure 為弱鍵的登記，不讀 layout。App 決定是否接受圖、如何保存及視窗 geometry。有 `QtPlotHost` 的圖先由 host `release()`，它會取消待重畫並改接 Agg。直接 Clear 清掉容器的動態 canvas 和登記，必要時換回 Agg，但不取消 host 的重畫計時器。

要從原生 Figure 輸出 PNG 而非擷取 widget 像素，呼叫 [`figure_export.render_figure_png`](figure_export.py)。Caller 保證沒有並行的渲染或圖形修改；live Figure 在 owner thread 渲染。Caller 指定 `figsize`（英寸）與 `dpi`，也可傳英寸座標的 `bbox_inches`。成功或失敗都恢復原 Figure 尺寸，不轉移 canvas 或登記 pyplot Figure。

## Thread 與 rendering 邊界

QtPlotHost 以 50 ms 間隔合併 redraw，不合併 artist 更新。Final refresh 同步畫最新內容。Worker 如何把已顯示圖的修改交給 owner，見 [Plots 的原生 Matplotlib 更新](../../plotting/README.md#原生-matplotlib-更新)。互動 widget 也可在 GUI thread 自持 `FigureCanvasQTAgg`。

Package 延遲載入 Qt 與 Matplotlib 匯出。初始化接線見 [GUI runtime](../README.md#process-runtime-runtimepy)。Mathtext lock 與 prewarm 保護字型解析，不保證其他 Matplotlib 操作可在多個 thread 執行。

[ADR-0072〈即時圖工具與機制〉](../../../../docs/adr/0072-module-boundaries.md#即時圖工具與機制)界定 lab 的 artist callbacks 與 framework host。[ADR-0092〈圖形產物與呈現〉](../../../../docs/adr/0092-experiment-figure-presentation.md#圖形產物與呈現)定義圖的所有權及保存邊界。[ADR-0092〈繪圖與限制〉](../../../../docs/adr/0092-experiment-figure-presentation.md#繪圖與限制)說明 draw lock 不替代資料所有權。
