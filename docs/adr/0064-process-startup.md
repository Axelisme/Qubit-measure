---
status: accepted
---

# 0064 — GUI process startup 與 app composition

## 脈絡

獨立 GUI app 需要共用的程序啟動順序，但每個 app 的 controller、window 與 domain services 不同。這裡的 runtime 是 GUI process runtime，不是 experiment acquisition runtime，也不是 Python 執行環境。

## 決策

Repo root 的 `apps/measure.py`、`apps/fluxdep.py`、`apps/dispersive.py` 各提供 `main(argv)` 組合根。`scripts/app/` 只委派該函式。Measure MCP 由組合根注入 `apps.measure`，需要時以該 module 啟動 GUI，見 [[0068]]。

Launcher 擁有 CLI 解析與程序入口，把每次啟動的選項交給 shared runtime。`gui.launcher` 提供共用的 CLI 轉換；app 不透過 CLI parser 組裝 domain services。

App 宣告固定的 process requirements，並提供 app-specific composition。`gui.runtime` 協調共用的 logging、Qt application、rendering 初始化、remote adapter 啟停與程序返回碼。App 組裝 controller、window、domain services 與自己的 remote adapter。Runtime 不決定 remote method、guard 或 app state。

Runtime 提供 app lifecycle 接點並控制啟動順序。App 在接點內觸發自己的 startup workflow，透過既有 owner interface 執行。Composition 決定建立與注入哪些模組，startup 不接管 State、service 或 registry 的寫入權威。Dialog 與 control port 不接收 app phase，啟動與手動開啟使用同一個 Entry dialog。這不要求每個流程另建 Coordinator class。

預設 session 還原腳本屬於框架，位於 `lib/zcu_tools/gui/app/measure/default_startup.py`；`zcu_lab/` 只放使用者自己的 startup 腳本。使用者於 2026-10-21 裁定：「這位置不對，預設startup腳本應該是放在lib裡框架層才對，不是讓用戶改的。」

Runtime 在 Qt application 建立後初始化 explicit plot host、shutdown callback 與繪圖鎖，不切換 process-wide Matplotlib backend。Plotting owner 維護 host 與 rendering 機制。Transport 擁有連線機制，app 擁有 remote capabilities 與 policy。停止 socket 或結束 Qt event loop 不代表 domain operation 已完成清理；operation 的取消與資源釋放由其 owner 負責。

## Measure 啟動腳本

Measure launcher 選擇一份可信 Python 檔，檔案定義 `startup(ctx)`。選擇規則如下：

- `--clean` 不執行任何腳本，包括預設腳本。它與 `--script` 互斥，同時給時報錯。
- 沒給這兩個選項時，執行框架的 `lib/zcu_tools/gui/app/measure/default_startup.py`。
- 給 `--script <path.py>` 時，只執行該腳本。自訂腳本若要預設行為，自己 import 並呼叫預設 `startup`，框架不自動串接。

Composition 將選好的 `Path` 注入 `MeasureGuiBehavior`。Lib 不 import zcu_lab，沿用 [[0072]] 的 C16 `framework-no-user` contract。框架沒有 simulation environment loader 或 `--simulate` 相容入口。腳本可以安裝模擬資源，也可以連線硬體、建立元件或開啟 tabs。`--clean` 也略過已保存的 Qt 外觀；無腳本時 app 開啟一般 Entry dialog。

視窗顯示且 Qt 事件迴圈啟動後，app 以既有 operation runner 在背景 worker 執行腳本。狀態列顯示進度，STARTUP gate 暫時禁止 Run，但不禁止腳本經 owner 操作 SoC 或 device。未捕捉錯誤保留已完成的命令與已登記的 callbacks，解除啟動鎖，並以含腳本路徑及可定位行號的對話框報錯。GUI 保持可用，不回滾成空 session，也不回退另一個腳本或模擬環境。

`StartupContext` 提供型別明確的狀態讀取與建立能力。Facet 將同步命令送回 owner thread，沿用原 owner 的驗證、gates 與例外。讀取只投影目前狀態，不讀硬體或重新 capture。阻塞的 SoC／device connect 僅限 script worker，owner callback 呼叫時在建立 operation 前拒絕。Tab 由腳本在來源就緒後建立，沒有 framework `restore_session` 或 pending 還原。

使用者於 2026-10-19 說明：「具體來說，是一個啟動腳本的定位，主題是一個函數，接受controller或是特定投影的facat，在app建立時自動完成一些操作，而simulate只是其中一種應用，也可以是自動載入preset以及建立component」。同日要求：「gui本身應該設計成對simulation無知，然模擬的認知集中在啟動腳本中」。因此框架提供一般操作能力，不依資源是模擬還是真實來決定啟動流程。

## 保存與關閉

Framework 只保存 `measure_layout_v1.json` 的視窗尺寸與左面板寬度。SoC、devices、entry／point、tabs 與輸入的重開政策由腳本決定，框架不保存、還原或遷移領域 session。RAM 的 `WorkspaceTab`／`WorkspaceSnapshot` 供 workspace 重建與實驗 reload 使用，不是磁碟 schema。

預設 `default_startup.py` 擁有 user cache 根目錄下的 `measure-session.json`。它依序嘗試上次 SoC、各 device、entry／point。保存的 point 為 None 時，成功開 entry 即是 global，可重開 tabs 並還原 input。保存了 point label 時，還須成功選取該 point；失敗略過 tabs，不回退 global。Entry 開啟失敗也略過 tabs。
使用者 2026-11-18 過目此條：「我大概看了一遍，基本上是没问题」，並說明這類規則「并不算是裁决，而算是建议」；它是 agent 的選擇，引用時視為僅供參考的先例。

Device 連線失敗時嘗試 remember 為未連線列。每項失敗記 log 並繼續，最後狀態列顯示一行摘要；略過的 tab 不會在稍後選來源時自動重試。腳本以 `on_close` 讀取當時 live state 並保存自己的檔案，不保存硬體設定或量測結果。

Entry 與每個 point 各自保存 alias。開 entry 載入 global 的 `aliases.yaml`，選 point 載入其 `points/<label>/aliases.yaml`。Inspect 保存所選 Destination，startup 以 `ctx.context.apply_aliases(aliases)` 寫有序 mapping，預設寫 global，明示目前 focus 的 label 才寫 point。未開 entry 時以 `no_context` 拒絕，不暫存 aliases。預設腳本不另存、不恢復 alias，也不建立第二份 alias 權威。需要初始化表的腳本先開 entry，可再選 point，然後明確呼叫此入口。使用者於 2026-10-20 說明：「startup寫入在預設不會出現，simulation場景用來初始化alias內容用的」。2026-10-29 的 global 文件組規則讓開 entry 後也可初始化 alias，不再要求先建 point，見 [[0067]]。

模板佔位符只由呼叫端在 `Template.bindings` 明填，session 與 startup 不提供預設值，也不保存或恢復模板綁定，見 [[0073]]。使用者於 2026-10-20 裁定：「你搞錯了吧，模板/alias是不同的東西，後者才是startup填的」。

使用者於 2026-10-20 說明：「框架提供restore session的功能太強勢了，等於是哪些要存哪些不要的認知，與我目前精簡框架與解偶的方向不合」。對 alias 裁定：「A，那腳本就不回復alias了」。同日明定：「那--clean的行為應該就是連預設腳本都不執行」「clean與script都給就抱錯」。

腳本用 `ctx.on_close(fn)` 登記無參數收尾。正常關窗與 MCP `app.shutdown` 都先停止 admission、取消及 drain 工作，再在 owner thread 反序執行 callbacks 一次，最後卸載 SoC 並執行其 release，再關閉 GUI 管理的 drivers。Drain 逾時不消耗 callbacks、不提前關硬體，可重試關閉。單一 callback 失敗記 log 並繼續後續清理。Callback 可使用同步 facets，不可等候 owner delivery 或提交新背景工作。強制 kill 不保證執行。

SoC 與 driver 的所有權見[〈啟動腳本交付的資源歸 GUI〉](#啟動腳本交付的資源歸-gui)。GUI 連線服務經 `make_soc_proxy` 自己建立的板子，以 `release_soc_proxy` 作為 release，前後各記一行 log，失敗記 log 後繼續。使用者於 2026-10-25 問「為什麼是先關log記錄再確定連線結束啊？我以為通常是反過來」，看過提議後裁定：「那你直接做吧，我赶时间，你可以直接坐在 main 上面。」Device 只有成功 register 後才移轉 GUI close 責任，拒絕的 driver 仍由 caller 處置。逐台 close 與 adapter 邊界見 [[0067]]，operation drain 見 [[0066]]，檔案保存權威見 [[0063]]。預設腳本的逐項失敗呈現與一般未捕捉 startup 錯誤不同，EventOrigin 責任界線見 [[0068]]。

### 啟動腳本交付的資源歸 GUI

**規則。** Startup 腳本在 `startup(ctx)` 返回時結束，GUI 活得比它久，所以腳本交給 GUI 使用的資源一律歸 GUI。腳本返回前，自己建立的每個資源要嘛交給 GUI，要嘛自己處置。`ctx.devices.register` 成功即把 driver 交給 GUI。`ctx.soc.install(soc, soccfg, release=...)` 即把 SoC 交給 GUI；`release` 是可選的無參數 callable，GUI 在卸載或換成另一個 SoC 後於 owner thread 呼叫一次。重裝同一實例時，省略 `release` 就沿用原函式；傳入新函式就取代舊函式，不執行舊的。GUI 自己連上的板子以 `release_soc_proxy` 作為 release。Release 失敗記 log，不阻斷替換或關閉。關閉時先卸載 SoC，再關 driver，因為板子可能讀取 driver，例如模擬後端。`ctx.on_close` 只做腳本自己的收尾，例如保存自己的檔案，不負責 GUI 持有的資源。

**例子。** 模擬 startup 以 `ctx.soc.install(environment.soc, environment.soccfg, release=environment.close)` 交出 SoC，register 每個 driver 後從 `environment.devices` 移出，不登記 `on_close`。GUI 關閉時先卸載 SoC，`environment.close` 釋放後端並關閉環境裡剩下的 driver，接著 GUI 關閉自己接管的 driver。預設腳本以 `ctx.soc.connect` 連板，GUI 自己釋放連線；它的 `on_close` 只保存 `measure-session.json`。

**邊界。** 適用全部 startup 腳本，包括預設腳本、kickstart 與模擬環境，長期規則。不要求 SoC 提供通用 close 方法。腳本不使用的資源不受此規則約束；Notebook 沒有 host，模擬環境的清理見 [[0072]]〈獨立模擬的組裝與清理〉。

**否決的選項。**

- 設備交給 GUI、SoC 留給腳本：SoC 與 device 行為不一致，且腳本返回後只能靠 `on_close` closure 讓 GUI 代為清理。
- GUI 對 SoC 與 device 都只借用：每次 Disconnect／Reconnect 都要先判斷能否關閉，與 [[0076]] 的 driver 生命週期衝突。
- 保留 caller 擁有 SoC、以 `on_close` 收尾：等於第二支關閉腳本，GUI 持有一段不知道在關什麼的清理碼。

**依據。** 使用者 2026-12-10 裁定，要求 SoC 與 device 行為一致，範圍是全部 startup 腳本。理由原話：「Start up 脚本，顾名思义就是启动时刻跑的脚本嘛。那它结束的生命周期就是脚本结束，GUI 启动会比它还要生命周期更久。那也就是说，理论上 GUI 要负责持有所有权」。原始討論未入庫。關閉時先卸載 SoC 再關 driver：designer 代裁，使用者未覆核。

## 邊界與核實

目前三個 standalone launcher（measure、fluxdep、dispersive）透過共用 runtime 啟動。Workflow 由 measure 的同一組合根承載，見 [[0067]]。`gui/runtime.py` 建立或取得 `QApplication`，呼叫 app assembly 與 lifecycle hooks，並在正常退出時停止已開啟的 remote adapter。只有 measure 使用這個 adapter，兩個分析 GUI 不開啟控制 socket。這只證明 standalone 入口的流程，不承諾嵌入既有 Qt host 時的 event loop 所有權，也不承諾 assembly、plotting 或 adapter 啟動途中失敗時完整清理。Runtime 不管理外部 agent session、Python profiles 或板端服務。

`GuiRuntimeSpec`、behavior hook、launch options 與 rendering 接線見 [`gui/README.md`](../../lib/zcu_tools/gui/README.md)。Measure 的公開 facets 與局部契約見 [measure app](../../lib/zcu_tools/gui/app/measure/README.md)、[`startup_context.py`](../../lib/zcu_tools/gui/app/measure/startup_context.py) 及 [預設腳本](../../lib/zcu_tools/gui/app/measure/default_startup.py)。
