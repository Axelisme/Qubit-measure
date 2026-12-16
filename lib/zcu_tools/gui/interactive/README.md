**讀者：** framework-dev。接上互動分析 Session，區分已提交狀態、指標預覽與終局。

# Shared interactive analysis

本套件不依賴 Qt。[`Session`](session.py) 在 owner loop 保存 detached state，提供訂閱和單步 Undo；[`plugin`](plugin.py) 定義 typed actions 與命令。Undo 取回上次成功提交前的快照，消耗該步，不產生 Redo。外部變更使快照過時時，owner 可呼叫 `clear_undo()`，不換現行狀態。關閉輸入後拒絕 mutation，dispose 後連讀取也拒絕。

Domain plugin 定義 state、action 和終局驗證。App service 持 session 並交付 operation 終局，frontend 只持指標預覽與畫面。[ADR-0067〈Adapter capability 與事件〉](../../../../docs/adr/0067-gui-application.md#adapter-capability-與事件)說明互動責任；[ADR-0072〈模組定位〉](../../../../docs/adr/0072-module-boundaries.md#模組定位)界定依賴方向。

[`SharedFluxPickPlugin`](flux_pick.py) 的 `set_lines` 收 `(half, integer)`，以裝置原生單位提交兩條有限且不重合的線。`conjugate` 收布林值，決定後續移動是否一起平移兩線。指標拖曳才用最小間距，`move_line` 不自動推開兩線。Swap 和同時只允許一筆的 Auto Align 都經 `set_lines`；Auto Align 完成時套到最新快照並保留其當前 flags，輸入已關閉則略過。終局沿用同一線位檢查，結果由注入的 app binding 建立。要接數值格，見 [`FluxPickFields`](../widgets/README.md)。
