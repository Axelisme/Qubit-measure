# Fluxdep UI

**讀者：** framework-dev、agent。查找 fluxdep 的 Qt 呈現 owner，以及 widget 與分析命令的接縫。

## 視窗與分析頁

`MainWindow` 接收 Controller，呈現 Spectra 與 Fit 頁。Spectra 頁把 **Spectrum** 下拉選單、**Remove** 和 Align／Sample 階段放在同一列，互動 editor 使用下方的整個寬度。未選光譜時，只隱藏階段按鈕。
載入與匯出 dialog 收集輸入，將命令交給 Controller，不另建領域 State。
`AnalyzePanelWidget` 在第一次進入 Fit 頁時建立，之後切頁只隱藏，保留分析階段狀態。
`FilterStage` 與 stage controls 呈現已提交的選點與遮罩，數值計算交給 app owner。

`interactive/` 擁有定線、OneTone、TwoTone 與預覽的 Qt widgets 和 canvas。
Widget 連接 `FluxDepInteractiveOwner` 的 live context，不以畫面是否可見決定草稿是否存在。
Active spectrum 只決定顯示，切譜不退休其他 spectrum 的草稿。
Owner 與完整 pipeline 見 [fluxdep README](../README.md#architecture-and-owners)。

## 命令、結果與拆除

背景計算透過 owner-loop delivery 交回結果，不從 worker 直接寫 State。
TwoTone J3 的可捲動面板依序提供訊號處理、來源 1（|z|）、來源 2（S）、合併和顯示。
SG 視窗、中位數視窗與來源 2 的斜率上限顯示這張譜的數值預設。視窗欄用 MHz，旁邊顯示縮窗後的頻率點數。粗而短的掃描若無法使用明示視窗，視窗欄改顯示偵測器實際使用的寬度。
兩個來源的 NFA 欄填 `x`，代表 `NFA = 10⁻ˣ`。最近一次偵測的檢定數用來換算 NFA 和門檻；首次結果回來前兩格停用。若該來源沒有檢定格子，門檻欄留白並停用。
改任一格會把突出度重設為門檻減去該來源的雜訊水準，之後仍可手動改。門檻上限對應浮點數可表示的最小正 NFA；超出範圍時，訊息用欄位的 x 或 σ 單位表示。

改參數時，`set_settings` 驗證並立即提交。輸入不合法時，狀態列顯示錯誤，欄位回到已提交的值，不改 Undo 歷史。
背景投影經 80 ms 防抖後，以最新的已提交參數和選區找點。此時狀態列顯示 Calculating，Finish 停用；仍可用筆刷編輯選區。
投影結果顯示可見點數、藏起的點數、擦除格數，以及每個來源的門檻、突出度與雜訊水準。
筆刷預設 Erase，也可切換 Select。Clear 與 Perform on all 操作選區；Undo 還原上一筆選區或參數提交。
在 Display 組用 Background signal 切換 |z| 和 S。直方圖只計入有數值的格子，兩條黑線對應 Gray lower 和 Gray upper。
拖線或編輯數字都可調範圍。兩張底圖各自保留調整值；對應來源的門檻或突出度改變時，該範圍回到預設。
來源 1 和來源 2 的點可分開隱藏。在譜圖按住右鍵時，所有點暫時隱藏，放開後恢復各來源的設定。
Show erased area 疊出擦除的格子，關閉 Show origin 會讓選區外的底圖留白。這兩項都不改選區。Finish 才發布點。

搜尋與擬合數值由 `analysis.fluxdep` 擁有。
搜尋診斷圖由 `plotting.fluxdep` 建立原生 Figure，再由共用 `gui.plotting` 呈現。
Entry／component 選擇使用 [analysis_project](../../analysis_project/README.md)，不接 Measure 的硬體或 tab owners。

UI 回呼與訂閱經 LifetimeScope 登記，替換 editor 前先關閉它的 scope。
Window 關閉時 dispose interactive contexts 並 quiesce runner，單純 detach view 不終止 Session。
跨 app 的 owner 分界見 [ADR-0067](../../../../../../docs/adr/0067-gui-application.md)。
