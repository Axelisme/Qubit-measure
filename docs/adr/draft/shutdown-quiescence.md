---
status: draft
---

# 共用 shutdown 逾時與 quiescence

[ADR-0066〈Shutdown 與 device 資源〉](../0066-operation-lifecycle.md#shutdown-與-device-資源)區分現行共用 Qt driver 到期仍交付 callback，與 Measure 視窗另做的背景 drain 保護。本稿只規劃共用 driver 與無 handle 工作的剩餘契約。

## 待實作邊界

共用關閉先停止接受新工作，再請可取消的工作停止，等待所需的 domain 終局與 executor cleanup。到達期限只回報未完成，預設不執行強制關閉。若 app 提供強制退出，要明示未保存結果、未完成寫入和資源未清理的風險。

[背景 executor 的契約](../../../lib/zcu_tools/gui/README.md#owner-loop-execution-sessionadapters)說明現行可用的 drain 入口。各 app 確認哪些無 handle 工作要等。原紀錄沒有寫新契約的期限設定、重試介面，或是否改變現行 poll 拋錯後的處理。本稿不授權當前實作立即退出或自動恢復。

**依據。** 原確認日期未記錄。使用者 2026-11-18 過目，確認這是 agent 的建議，不是使用者裁定，只作為參考先例。

## 轉正條件

- 共用 timeout 不觸發預設 close callback。App 能回報未完成，並與使用者明示的強制退出區分。
- 各 app 列出要等的無 handle 工作，並由 owner 或 executor 驗證 quiescence，涵蓋工作與終局投遞。無 handle 的工作例子見 [ADR-0066〈Shutdown 與 device 資源〉](../0066-operation-lifecycle.md#shutdown-與-device-資源)。
- 關閉時的保存、remote teardown 和資源釋放須等所需工作清理。現行 Measure 的 startup 關閉 hooks 與硬體釋放順序見 [ADR-0064〈保存與關閉〉](../0064-process-startup.md#保存與關閉)；視窗的重試、強關與 remote teardown，見 [Measure `MainWindow` 的 `_perform_close`、`_on_drain_decision` 和 `_teardown`](../../../lib/zcu_tools/gui/app/measure/ui/main_window.py)。Registry、VISA sessions 與 `ResourceManager` 尚未補齊的清理邊界，另見[裝置斷線與 factory 草稿](gui-device-disconnect.md#待實作邊界)。
