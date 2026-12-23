**讀者：** framework-dev。接上互動分析 Session，區分已提交狀態、指標預覽與終局。

# Shared interactive analysis

本套件不依賴 Qt。[`Session`](session.py) 在 owner loop 保存 detached state 並提供訂閱；[`plugin`](plugin.py) 定義 typed actions 與命令。Session 保留最近 50 步。Undo 和 Redo 恢復快照，將剛離開的狀態存入反方向的歷史，並像一般提交一樣通知訂閱者。記入歷史的新提交會清除 Redo；`record_undo=False` 的提交保留兩邊的歷史。外部變更使快照過時時，`clear_history()` 清除兩邊的歷史，不換現行狀態。關閉輸入後拒絕 mutation，dispose 後連讀取也拒絕。

Domain plugin 定義 state 和 action。`PluginDefinition.finish()` 驗已提交快照，成功才關輸入，再從該快照建領域結果。組結果失敗不重開輸入。這不是 operation 結算：發布結果與釋放 operation 資源歸 app service，frontend 只持指標預覽與畫面。接線範例見 [Measure `AnalyzeService.finish_plugin`](../app/measure/services/analyze.py)：輸入已關後發生建構錯誤時，該 service 拆 Session、回收圖與 lease，再發布失敗。[ADR-0067〈Adapter capability 與事件〉](../../../../docs/adr/0067-gui-application.md#adapter-capability-與事件)說明互動責任；[ADR-0072〈模組定位〉](../../../../docs/adr/0072-module-boundaries.md#模組定位)界定依賴方向。

[`SharedFluxPickPlugin`](flux_pick.py) 的 `set_lines` 收 `(half, integer)`，以裝置原生單位提交兩條有限且不重合的線。`conjugate` 收布林值，決定後續移動是否一起平移兩線。指標拖曳才用最小間距，`move_line` 不自動推開兩線。Swap 和同時只允許一筆的 Auto Align 都經 `set_lines`；Auto Align 完成時只移動對得齊的線，套到最新快照並保留其當前設定；沒移動的線由 `info()` 的 `alignment_error` 說明，下次提交就清掉。輸入已關閉則略過。建立時傳 `onetone` 說明譜的類型，它決定[比較振幅時怎麼取](../../analysis/fluxdep/README.md#auto-align-的訊號與判斷)。終局沿用同一線位檢查，結果由注入的 app binding 建立。要接數值格，見 [`FluxPickFields`](../widgets/flux_pick_fields.py)。
