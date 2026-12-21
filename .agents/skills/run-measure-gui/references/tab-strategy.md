# Tab 生命週期

**讀者：** agent。決定新建、重用、保存或關閉 GUI tab，或複製 point 內容時讀本頁。

## 新建或重用

同 adapter 連續調參或重複量測時，明確傳 `reuse_tab_id`。只有並排比較、換 adapter 或刻意保留獨立工作頁時才新建。重用參數與省略時的行為見 [Measure MCP〈共用輸入與自訂步驟〉](../../../../lib/zcu_tools/mcp/measure/execution.md#共用輸入與自訂步驟)。

重用前查 tab 現況，確認上一操作已結束，並依下一節核對上一個 Run 的 raw 及本次判斷需要的分析、圖片與寫回證據，記下實際路徑。Recipe 的 Reset 契約見 [Measure MCP〈Tab cfg 協定〉](../../../../lib/zcu_tools/mcp/measure/operations.md#tab-cfg-協定)；要維持的 cfg overrides 或分析選項重新傳入。需要比較舊結果時，先依下一節保存證據再 reset。

完成條件：新建或重用的理由已確認，重用時要保留的證據已存、所需設定已傳入。

## 證據保存與補救

終態不等於已保存。依 [Measure MCP〈分析、互動與寫回〉](../../../../lib/zcu_tools/mcp/measure/operations.md#分析互動與寫回) 解讀逐項收據、路徑與錯誤。有缺的 raw 或必要分析證據先補存；核對完成前維持 tab 現況。無法補齊就保留 tab，記缺口並求助。

重分析同一 Run 會替換同 pane 的圖，之後保存也可能覆寫同名 canonical 圖檔。需要比較時，先依上方 MCP 的分析契約保留舊圖，並保留對照所需的分析設定。保存逾時先按 [Run measure GUI〈處理逾時、斷線與 stale〉](../SKILL.md#4-處理逾時斷線與-stale) 查狀態。

完成條件：已確認必要證據與實際路徑，或已依上段保留 tab、記缺口並求助。

## 使用者的 tab 與清理

使用者的 tab 預設保留；操作前核對當次授權及現有內容。每輪裁定後及任務結束時，清理該輪或任務開的 agent tab。仍需比較或重分析的先保留，在 round 記理由。

關閉前確認 target、操作已結束、保存是否完整及授權是否涵蓋關閉；只用明確的 `tab_close`。Agent 自己開且保存完整的 tab 不另取關閉授權；關使用者的 tab 或 discard 未保存內容須當次明確授權。缺條件就保留並說明下一步。工具的 busy 與未保存資料檢查見 [Measure MCP〈傳輸與關閉〉](../../../../lib/zcu_tools/mcp/measure/operations.md#傳輸與關閉)。

完成條件：每個待清理 tab 的處理都有保存與授權依據，使用者 tab 的變更均有當次授權。

## 複製 point 時檢查過時參數

建立 point 時沿用 Global 或別的 point 的內容，或自己把值抄過來，都要當場檢查哪些參數會過時。

1. 列出新舊 point 有哪些條件不同，例如 flux、cooldown、讀出設定。
2. 逐項判斷參數是否受這些差異影響。例如 flux 變了，qubit 頻率、π pulse 和讀出頻率可能過時；線路延遲通常不受影響。
3. 在 round 記下過時的參數、原因和要用什麼量測更新。

過時的參數重新校準前，不拿去量測或校準。不確定是否過時的，當成過時處理。
