**讀者：** operator、agent、lab-author、framework-dev。依工作查 Measure MCP 工具、Recipe 作者契約或 GUI 程序內的 RPC。

# Measure MCP

## 按工作查閱

- 連接 GUI：先讀[連線與觀察](operations.md#連線與觀察)。要啟動新程序時，再查 [Startup scripts](operations.md#startup-scripts)。設定裝置或查 adapter guide 時讀 [Setup 工具](operations.md#setup-工具)。
- 追蹤工作：逾時或斷線先查[如何接續觀察](execution.md#timeouts-and-reconnection)。要停止工作或查缺參，讀[取消與缺參](execution.md#取消與缺參)。
- 執行量測：查[執行 Recipe 檔](execution.md#執行-recipe-檔)、[Workflow tools](operations.md#workflow-tools) 或[分析、互動與寫回](operations.md#分析互動與寫回)。改草稿讀 [Tab cfg 協定](operations.md#tab-cfg-協定)，改持久文件讀 [Point 檔案讀寫](operations.md#point-檔案讀寫)。
- 編寫 Recipe：從[作者 API](recipe-authoring.md#作者-api)查輸入宣告、分析、保存與[取消時的收尾](recipe-authoring.md#取消與錯誤)。
- 維護 GUI 程序內的方法：讀[程序內 RPC 與 MCP 的分工](#程序內-rpc-與-mcp-的分工)。

以下文件用 holder 指目前持有 GUI 控制權的身份，用 capture 指 tab 或操作固定使用的來源，用 pane 區分 Primary 與 Post 分析。Admission 是 GUI 接受操作前的檢查。原生回覆指 GUI RPC 本身的回覆，尚未由 MCP 封裝。

建立 library 範本前，先讀 [Library template RPC](operations.md#library-template-rpc)。其他操作查[具名視窗](operations.md#具名視窗)、[Context snapshot](operations.md#context-snapshot)與[日常和細部操作](operations.md#日常與細部操作)。

## 固定工具與 RPC

工具名與 schema 由 [`assembly.py`](assembly.py) 組裝。工具清單固定，不隨 recipe 或 GUI catalog 增減；重名時組裝失敗。

| 需求 | 入口 |
| --- | --- |
| 連線、查進度或接手 | `connect`、`status`、`wait`、`cancel` |
| 原生方法、視窗與裝置 | `rpc_list`、`rpc_describe`、`rpc_call`、`dialog_screenshot`、`device_setup`、`recipe_guide` |
| 執行 recipe 檔 | `recipe_run`，見[執行 recipe 檔](execution.md#執行-recipe-檔) |
| 操作 tab 與草稿 | `tab_close`、`draft_read`、`draft_describe`、`draft_edit` |
| 分析、交接與寫回 | `tab_analyze`、`tab_interact`、`answer_and_wait`、`apply_writeback` |

原生 RPC 用 `rpc_list` 找方法、`rpc_describe` 查參數與放行條件，再 `rpc_call`。GUI [wire 方法與欄位](../../gui/app/measure/remote/README.md) 由 GUI owner 定義。Workflow 入口見 [Workflow tools](operations.md#workflow-tools)。

Agent 要準備連線、執行及核對保存，先看 [run-measure-gui](../../../../.agents/skills/run-measure-gui/SKILL.md)。要規劃量測、分輪驗收或判斷結果，先看 [measure-task](../../../../.agents/skills/measure-task/SKILL.md)。

## 程序內 RPC 與 MCP 的分工

GUI 的 [Measure RPC](../../gui/app/measure/remote/README.md) 定義 wire 契約。改方法輸入時先核對[放行條件](../../gui/app/measure/remote/README.md#authority-and-dispatch)與[草稿欄位](../../gui/app/measure/remote/README.md#草稿讀寫)。改取消時核對 [operation 生命週期](../../gui/app/measure/remote/README.md#operation-lifecycle)與 [Run scope](../../gui/app/measure/remote/README.md#run-scope-control)。查原生回覆與來源時讀 [Completion and provenance](../../gui/app/measure/remote/README.md#completion-and-provenance)。

MCP 將 GUI operation ID 映射為 [session handle](operations.md#連線與觀察)。查 Recipe 如何轉送取消、彙整結果，讀[跨程序投影](execution.md#跨程序投影)與 [Runtime 與回覆](execution.md#runtime-與回覆)。

MCP 的 stdio、GUI 的本機 socket 及 live catalog（GUI 目前可用的方法表）的分工見 [ADR-0068〈分層與連線〉](../../../../docs/adr/0068-remote-transport.md#分層與連線)和[〈Method 與一致性〉](../../../../docs/adr/0068-remote-transport.md#method-與一致性)。啟動組合根與 profile 見 [mcp_servers](../../../../mcp_servers/README.md)。

## 維護工具說明

Server instructions 保留入口索引與共用 execution 生命週期。Recipe 的用途寫在它自己的檔案第一行。
Tool description 與 schema 說明參數、回覆與錯誤，第一句寫用途與搜尋關鍵字。
一般 tool description 的中位數約 150 字元是寫作目標，不是 gate 的硬上限。
硬預算與檢查命令見 [Measure MCP text budget](../../../../tools/README.md#measure-mcp-text-budget)。
Launch 授權硬規則仍在 instructions 或 `connect` description 留一句。

## 驗證

`tests/mcp/measure/` 經 public tools/session 與 recording transport 驗證 recipe、分析、catalog、連線、holder admission 與 operation。GUI remote/service 測試驗證 socket 與 GUI-origin 路徑。離線選集只用 fake/mock，不啟動真儀器；fixture 與測試歸屬見 [測試 README](../../../../tests/README.md)。

## 跨模組契約

- [ADR-0065〈固定來源與 Form library key〉](../../../../docs/adr/0065-cfg-editing.md#固定來源與-form-library-key)：表單來源何時重新捕捉。
- [ADR-0066〈取消與互動〉](../../../../docs/adr/0066-operation-lifecycle.md#取消與互動)與 [ADR-0095〈路徑、選擇器與跨 process 投影〉](../../../../docs/adr/0095-workflow-recipe-cooperation.md#路徑選擇器與跨-process-投影)：GUI 終局與腳本取消的分界。
- [ADR-0067〈Adapter capability 與事件〉](../../../../docs/adr/0067-gui-application.md#adapter-capability-與事件)：分析互動由 GUI owner 提交。
- [ADR-0075〈四層〉](../../../../docs/adr/0075-agent-interface-layers.md#四層)：agent、recipe、GUI 草稿與持久文件的接口。
