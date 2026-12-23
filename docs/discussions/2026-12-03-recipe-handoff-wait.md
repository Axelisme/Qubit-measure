---
date: 2026-12-03
status: active
superseded_by: null
related:
  - ../adr/0075-agent-interface-layers.md
  - ../../lib/zcu_tools/mcp/measure/README.md
basis:
  repo:
    main: f38c8a925aace46b2958692ad152279c3f3d362c
---

# Recipe 交接的等待預算

## 結論

2026-12-03，使用者選一個 `answer_and_wait` 工具，讓名稱明示答覆送達後還會等待。啟動 recipe、回答問題和結束互動分析共用同一個逐次呼叫的等待機制。等完預算不停止腳本，可持同一 execution ID 接續查詢。

## 為什麼不叫 answer

Single fluxonium 校準時，recipe 可能先等量測和分析，之後才提供 execution ID。舊 `answer` 也會等下一個問題或結果，但使用者指出名稱只像送達確認，沒表示會等。

當時選讓啟動、`answer_and_wait` 和 `tab_interact` 結束互動分析的 `done` 先確認動作，再等到下一個問題、互動或終態。已送達的答案、已完成的互動隨即從此次待辦移除；由 recipe 的 `ask` 決定何時再提問。每次呼叫設 `timeout` 0–300 秒，預設 300。指定零秒時確認後回當前進度；用完預算則由 caller 以同一 execution ID 呼叫 `wait`。這是呼叫等回覆的上限，不是讓尚未回答的問題逾時。

這次裁定的公開工具見 [ADR-0075〈Recipe 等到下一個交接〉](../adr/0075-agent-interface-layers.md#recipe-等到下一個交接)，無人回答時的停等契約見[〈Async 協作與控制命令〉](../adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)。答題的 request ID、execution ID 的 session 範圍和續等參數，見 [Measure MCP〈Runtime 與回覆〉](../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆)。當時 recipe 的 done 與獨立分析的 done 等待預設不同；Measure 的互動分析後來已刪除，見 [ADR-0067〈Adapter capability 與事件〉](../adr/0067-gui-application.md#adapter-capability-與事件)。
