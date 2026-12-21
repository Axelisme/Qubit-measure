---
name: run-measure-gui
description: GUI 操作。透過 measure-gui MCP 連線或啟動 GUI、執行量測、保存或 writeback、追蹤 execution，或處理逾時、stale、中斷與使用者接手時使用。
---

# Run measure GUI

**讀者：** agent。核對 GUI 現況，透過 Measure MCP 執行授權內的操作並確認結果。

規劃或恢復任務、裁定結果與沉澱經驗，見 [Measure task](../measure-task/SKILL.md)。

## 1. 核對 GUI 現況

開始或恢復操作時，先讀 `measure-gui` MCP 初始化回覆的 `instructions`，再依 [Measure MCP〈連線與觀察〉](../../../lib/zcu_tools/mcp/measure/operations.md#連線與觀察) attach 既有 GUI。用 `connect` 回覆的 `status` 核對 entry、context、裝置及執行中操作，另查頂層 `control` 確認控制身份。用實際狀態校正任務文件的上次觀察。每次 `connect` 都明填 `label`，用這次工作的名稱；重新連線時省略 `label` 會沿用上次的身份，GUI 會顯示成另一件工作。

`status().running` 列出所有進行中的 GUI 操作，並寫明誰啟動（`by`）、在做什麼（`doing`）、跑了幾秒（`elapsed_s`）。

只有當次授權涵蓋啟動 GUI 才 launch。`launch` 開的是 MCP server 所在 checkout 的 GUI；要用另一個 worktree 的程式時，從那個 worktree 啟動 GUI，再用 `connect` attach。Attach 本身不連硬體，startup script 可能會；依 [Measure MCP〈Startup scripts〉](../../../lib/zcu_tools/mcp/measure/operations.md#startup-scripts) 審閱腳本及選資料根。需換 `project_root` 時先關舊 GUI，再依該節啟動新 GUI。離線 FTF 依 [FTF 環境〈建立 entry 與啟動〉](../../../zcu_lab/simulation_envs/FTF/README.md#建立-entry-與啟動) 準備 YAML 與啟動腳本。Token 保密；認證或 wire 不相容時，先修復連線再送動作。

查核目前 SoC 的模擬來源時，依 [模擬環境〈查核目前的模擬來源〉](../../../zcu_lab/simulation_envs/README.md#查核目前的模擬來源) 讀這次 GUI 的 session log。

有硬體副作用前，核對仍有效的接線、裝置模式、限制與當次授權。缺少會影響操作的條件時先問使用者，只推進不依賴該條件的操作。

完成條件：所連環境、操作對象與 live operation 已核對；下一步所需的硬體條件與授權已確認，缺項則暫停等待必要輸入。

## 2. 選擇 MCP 入口與 tab

工具選擇與共用 execution 生命週期依 server instructions。Client 延後載入 tools 時，先搜尋 `recipe_run` 或共用分析／控制工具。參數與回覆查工具描述及 [Measure MCP〈固定工具與 RPC〉](../../../lib/zcu_tools/mcp/measure/README.md#固定工具與-rpc)。依其 [〈日常與細部操作〉](../../../lib/zcu_tools/mcp/measure/operations.md#日常與細部操作) 選符合目標的 recipe 或細部 RPC。執行 recipe 前，讀該 recipe 檔與 `recipe_guide(adapter)`；要改流程時依 [Measure task〈執行並留下證據〉](../measure-task/SKILL.md#4-執行並留下證據) 用任務目錄的副本。分析既有資料與接手互動分析，分別查 [〈分析、互動與寫回〉](../../../lib/zcu_tools/mcp/measure/operations.md#分析互動與寫回) 的 `tab_analyze` 和 `tab_interact`。按 [Measure task〈開 round ticket〉](../measure-task/SKILL.md#3-開-round-ticket) 決定是否需補量測。

需要調整等待或接續同一 execution 時，讀 [Measure MCP〈Runtime 與回覆〉](../../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆)。裝置 setup 的等待與非同步入口另見 [〈Device setup 的等待〉](../../../lib/zcu_tools/mcp/measure/operations.md#device-setup-的等待)。

新建或重用分頁、再次執行同 adapter recipe，依 [Tab 生命週期〈新建或重用〉](references/tab-strategy.md#新建或重用)。建立 point 時沿用 Global 或別的 point 的內容，或自己把值抄過來時，依 [Tab 生命週期〈複製 point 時檢查過時參數〉](references/tab-strategy.md#複製-point-時檢查過時參數) 當場檢查。

Guard 依操作需要讀完整觀察：tab 用 `tab.snapshot`，SoC 用 `soc.info(include_cfg=true)`，裝置用 `device.snapshot`。Cfg 寫入與 Run 前再依 [Measure MCP〈Tab cfg 協定〉](../../../lib/zcu_tools/mcp/measure/operations.md#tab-cfg-協定) 讀根草稿的 input、values 與 errors 作 guard；摘要不能代替這些觀察。

讀寫作用中 point 的參數、library 或 aliases 前，依 [Measure MCP〈Point 檔案讀寫〉](../../../lib/zcu_tools/mcp/measure/operations.md#point-檔案讀寫) 取得檔案與已安裝版本。直接編輯前依該節確認 holder，編輯後呼叫 reload，依回覆的 revision 核對安裝；watcher 先安裝時也依該節核對。再把證據交回 round。

完成條件：入口、recipe 輸入、tab 選擇與必要 guard 已核對，複製來的過時參數已重新校準，或仍暫停使用。

## 3. 執行並核對保存

步驟已確定且無需中途判讀時批次操作；下一步依賴新證據時停在判斷點。共用同一 live resource 時先安排執行順序。

保存或 writeback 前核對目標；只批准部分寫回時，逐項核對授權並明確傳入所選 items。回覆後依 [Measure MCP〈分析、互動與寫回〉](../../../lib/zcu_tools/mcp/measure/operations.md#分析互動與寫回) 核對逐項寫回及保存收據。要比較同 pane 的新舊分析，或保存不完整時，讀 [Tab 生命週期〈證據保存與補救〉](references/tab-strategy.md#證據保存與補救)，查舊證據留存及缺項的處理步驟。

保留 execution ID；全域 status 不是完整歷史。需要完整的原生證據或要區分等 execution 和等 GUI operation 時，按 [Measure MCP〈Runtime 與回覆〉](../../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆) 查詢。把可追溯的操作、結果、實際產物位置及失敗／未知項目交給 [Round〈Round 模板〉](../measure-task/references/round.md#round-模板)。

完成條件：round 能追溯操作結果與已確認的保存位置；直接編輯的 point 有安裝證據或已記為失敗／未知，保存缺口及待查事項亦已列出。

## 4. 處理逾時、斷線與 stale

逾時、斷線、busy、stale 或缺完成回覆時，先查 status、相關 snapshot 與確認保存的檔案。區分已完成、仍執行、失敗與未知，再決定下一步。只有確認未執行或已失敗，且重試仍在授權內，才考慮重送；未知時保留暫停，記已核對的範圍與缺口並求助。

Run 回 `failed` 但訊息說資料已保留時，先 Save，不重新量測。

- Client timeout：工作不因等待逾時取消；按 [Measure MCP〈Runtime 與回覆〉](../../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆) 查當次狀態，不自動重跑 recipe 或 mutation。
- GUI 重連：依 [Measure MCP〈連線與觀察〉](../../../lib/zcu_tools/mcp/measure/operations.md#連線與觀察) 從 status 重新找 handle，不沿用舊 op。舊 execution ID 在新 MCP session 只作觀察線索，不能接續。
- Post `result_read` 失敗：依 [Measure MCP〈Runtime 與回覆〉](../../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆) 以 snapshot 核對結果來源後讀回。來源已被取代時回報 superseded，不重跑或拿新結果代替。
- 寫回狀態 unknown：依 [Measure MCP〈分析、互動與寫回〉](../../../lib/zcu_tools/mcp/measure/operations.md#分析互動與寫回) 用回覆的 recovery 查收據，核對 submission、已確認項目及固定目的地，再決定後續處理。
- Reload 驗證失敗、revision mismatch 或 watcher 已安裝候選：依 [Measure MCP〈Point 檔案讀寫〉](../../../lib/zcu_tools/mcp/measure/operations.md#point-檔案讀寫) 判斷；非 holder 不重送。
- Cancel 只請求停止，用 wait/status 確認 cleanup 終局。結束 MCP session 前先確認 [Measure MCP〈傳輸與關閉〉](../../../lib/zcu_tools/mcp/measure/operations.md#傳輸與關閉) 的斷線界線，不能把斷線當停止。

完成條件：每項未結操作都有目前狀態與後續處理，狀態未知的已回報到任務紀錄並列出還缺哪項確認。

## 5. 處理使用者中斷與接手

使用者中斷時只保存必要狀態，等待新指示才繼續。使用者接手或更正設定後，以現況與新指示判斷下一步。兩種情況都依 [Map〈恢復與交接〉](../measure-task/references/map.md#恢復與交接) 處理；該節涵蓋如何核對現況和保留使用者修改。

欠缺硬體資訊、操作風險或授權須由使用者決定時，交代觀察、已試操作、選項及待答問題。使用者離線時依有效 policy 處理；未獲授權的操作暫停。

通知與背景執行只用 runtime 提供的能力；跨夜前確認程序可繼續與通知可送達。

完成條件：任務紀錄已有停止位置、未結操作及接續條件，暫停的操作仍在等指示，接手後的下一步有 GUI 現況依據。
