# Tab 生命週期

**讀者：** agent。決定新建、重用、保存或關閉 GUI tab，或驗證沿用值時讀本頁。

## 新建或重用

同 adapter 連續調參或重複量測時，明確傳 `reuse_tab_id`。只有並排比較、換 adapter 或刻意保留獨立工作頁時才新建。重用參數與省略時的行為見 [Measure MCP〈共用輸入與自訂步驟〉](../../../../lib/zcu_tools/mcp/measure/README.md#共用輸入與自訂步驟)。

重用前查 tab 現況，確認上一操作已結束，並依下一節核對上一個 Run 的 raw 及本次判斷需要的分析、圖片與寫回證據，記下實際路徑。Recipe 的 Reset 契約見 [Measure MCP〈Tab cfg 協定〉](../../../../lib/zcu_tools/mcp/measure/README.md#tab-cfg-協定)；要維持的 cfg overrides 或分析選項重新傳入。需要比較舊結果時，先依下一節保存證據再 reset。

## 證據保存與補救

終態不等於已保存。依 [Measure MCP〈分析、互動與寫回〉](../../../../lib/zcu_tools/mcp/measure/README.md#分析互動與寫回) 解讀逐項收據、路徑與錯誤。有缺的 raw 或必要分析證據先補存；核對完成前維持 tab 現況。無法補齊就保留 tab，記缺口並求助。

重分析同一 Run 會替換同 pane 的圖，之後保存也可能覆寫同名 canonical 圖檔。需要比較時，先依上方 MCP 的分析契約保留舊圖，並保留對照所需的分析設定。保存逾時先按 [Run measure GUI〈處理逾時、斷線與 stale〉](../SKILL.md#4-處理逾時斷線與-stale) 查狀態。

## 使用者的 tab 與清理

使用者的 tab 預設保留；操作前核對當次授權及現有內容。每輪裁定後及任務結束時，清理該輪或任務開的 agent tab。仍需比較或重分析的先保留，在 round 記理由。

關閉前確認 target、操作已結束、保存是否完整及授權是否涵蓋關閉；只用明確的 `tab_close`。Agent 自己開且保存完整的 tab 不另取關閉授權；關使用者的 tab 或 discard 未保存內容須當次明確授權。缺條件就保留並說明下一步。工具的 busy 與未保存資料檢查見 [Measure MCP〈傳輸與關閉〉](../../../../lib/zcu_tools/mcp/measure/README.md#傳輸與關閉)。

## 沿用值驗證

`cloned_from` 表示從其他工作點或條目複製。用於本工作點前至少快速驗證一次，記來源、驗證條件與結果。既有 offline 證據須能回答當前適用性；需要新硬體或資料操作時，驗證範圍由當次授權與 policy 決定。

按用途驗證：頻率可先做授權內短掃描；pulse 可用 Rabi 週期與第一個峰核對；讀出參數對照當前資料與讀出條件。證據不足就標「沿用、尚未驗證」，暫停依賴它的操作或求助。

驗證通過才決定使用或寫回。呼叫 `apply_writeback` 前核對候選及目的地。只批准部分時逐項核對授權，按 [Measure MCP〈分析、互動與寫回〉](../../../../lib/zcu_tools/mcp/measure/README.md#分析互動與寫回) 明確傳入所選 items。
