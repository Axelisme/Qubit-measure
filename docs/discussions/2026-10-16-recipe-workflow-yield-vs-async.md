---
date: 2026-10-16
status: superseded
superseded_by:
  - docs/adr/0062-experiment-workflow.md
  - docs/adr/0075-agent-interface-layers.md
related:
  - docs/adr/0075-agent-interface-layers.md
  - docs/adr/retired/0053-owner-scheduler-and-gate-presence.md
  - docs/adr/0062-experiment-workflow.md
  - docs/discussions/2026-10-12-agent-interface-layers.md
basis:
  - "repo@8e0f25cd1，討論時的 main HEAD"
  - "Python 3.13；repo 內沒有 asyncio 或 qasync 依賴"
---

# Recipe 與 workflow 的協作模型：generator、阻塞函式或 async（已取代）

## 結論

2026-10-16，使用者選擇保留 driver 驅動的 generator，讓 recipe 仿 workflow 改用有型別的 `yield from` helper，將腳本等待工作和等待 agent 判斷分開。停止類控制在 Run 進行中就能生效；workflow tunables 則在步驟邊界讀入。不支援要 Run 在進行中就作出反應的帶資料訊息。2026-10-22 改用 `async def`／`await`；接替的作者契約在 [ADR-0095〈Async 協作與控制命令〉](../adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)。Workflow run 如何用 operation 追蹤，見 [ADR-0062〈一個 Run 的 Operation〉](../adr/0062-experiment-workflow.md#一個-run-的-operation)；Pause／Resume 的去向與現行 tunables 的讀取時機見同篇[〈問題與決策〉](../adr/0062-experiment-workflow.md#問題與決策)。

## 兩套 generator

10-12 的分層討論先定[由誰選介入點](2026-10-12-agent-interface-layers.md#討論中使用者的判斷與修正)，也指出[舊 workflow 的 yield 只能等 runtime](2026-10-12-agent-interface-layers.md#留下的問題)。

使用者把腳本交出資訊、等待 agent 或人判斷、收到答案後繼續，比作非同步 I/O。使用者指出 `Generator[Y, S, R]` 的每個 yield 共用一種 send 型別，effect 還得由 driver 解讀。使用者也問 agent 或人能否依 liveplot 主動送訊息給腳本。

以討論時的 commit 計，`zcu_lab/recipes/` 的 11 個 recipe 有 32 處 yield。它們交出 `RunOperation`、`AnalyzeOperation` 或 `WritebackQuestion`，卻都只收 `RecipeDelivery` tuple。11 個檔案重複寫 `assert isinstance(run, RecipeRun)`。Driver 在各 execution 的 daemon thread 以 `send`、`throw` 推進；等回答用 `Condition.wait_for`，不把 generator 存起來或留待另一個 MCP 呼叫推進。

`zcu_lab/workflows/` 有 23 處 `yield from`。Engine 在專用 QThread 處理 Run、Device、Wait effect，send 型別是 `None`。作者用 `yield from env.run(...)` 拿有型別的 `Completed | Failed`，整套 workflow 不需 cast。故這次選 recipe 也用有型別的 helper。當時用 `yield from tab.run_step(...)`、`yield from ask(question)` 示意分別取得不同型別的結果。Run、Analyze、Device、Wait 是等待 driver 做確定的工作；`WritebackQuestion` 則是把判斷交還 agent 或人。

## 主動訊息的三種時機

| 訊息 | 當時的機制或取捨 |
| --- | --- |
| 直接控制正在做的工作 | MCP cancel、finish_early、GUI Stop 及 workflow Pause、Stop 用同一個 stop event。Acquire 在 round 內輪詢，ramp 和 `wait_until` 也檢查，不由腳本分辨哪個來源先到。 |
| 帶資料，在步驟邊界讀入 | Workflow tunables 是帶 revision 的 JSON，每步開始讀一次。先 Pause、修改、Resume 重做，可涵蓋多數執行中改參數的情況，代價是當步已用的時間。 |
| 帶資料，要求 Run 在進行中作出反應 | 未採用。結果會隨到達時機而異，難重現和測試，也破壞腳本負責確定性工作的分工。 |

查核只找到一次主動介入：agent 看 live 圖後 cancel，保存了部分結果。本文沒有逐一記錄其他命令的部分結果處理。未查到 Pause、tunables 或成功 finish_early 的使用。2026-10-06 的未入庫提案也把跳點、改 flux 清單、回頭重跑列為範圍外，且否決等當前點量完才停。

## 為什麼當時沒有改用 async

改成有型別的 generator helper 只需改 recipe 框架與 11 個 recipe，和 `await` 一樣可讓每個呼叫各有回傳型別。普通阻塞函式案在 worker thread 直接跑每步，取消丟例外，也能完整標型別，但估計要改兩個 driver、55 處呼叫和約 150 行測試，也回到使用者 2026-10-06 否決的做法：將 workflow 寫成普通函式，把暫停藏在 `env.run` 的阻塞中。使用者當時要求保留 `yield` 控制流程，因此提議撤回。

Async 案估計需改約 4,000 行 driver，讓每個 execution thread 跑 loop 並用 `to_thread` 包阻塞呼叫。它能讓腳本依先到事件選分支，但當時沒有這類需求。停止本就由 driver 和 port 中止當前工作，不交作者處理。以等裝置之際收到 Stop 為例，`asyncio.wait` 能知哪件事先到，不能中斷 `to_thread` 裡已在執行的阻塞硬體呼叫。原有的阻塞做法是讓裝置 `setup_device` 收協作式 `StopSignal`，並讓計時的 `wait_until` 呼叫 `event.wait(remaining)`。當時列的代價之一是必須推翻 ADR-0053。該 ADR 只說當時不為 GUI scheduler 做 asyncio adapter，並未論及 worker 上的 loop；舊條文見 Git `65ce6a2f3`，[退役頁](../adr/retired/0053-owner-scheduler-and-gate-presence.md)列現行去向。Repo 當時沒有 asyncio 或 qasync 依賴。

## 留下的問題

當時列出兩個重評 async 的條件：需要 Run 在進行中回應帶資料訊息，或出現 Web／headless 使用方。若只要在腳本選的位置收資料，先考慮 `yield from env.receive(SpanUpdate)`，由作者宣告接收點，訊息寫入 journal。當時 ADR-0075 把 workflow 的 agent yield 留給另一項重構。交還控制權的程式碼還不存在，先列為有型別的 `ask` 待設計。

## 後記（2026-10-22）

10-21 的[三角色協定](2026-10-21-three-role-protocol.md)先具體區分 Wait、Ask、Signal。10-22 先[移除 `Signal`](2026-10-22-workflow-single-generator.md#signal)；[單一 generator 設計的後記](2026-10-22-workflow-single-generator.md#後記2026-10-22)記下使用者為何改採原生 Python 語法，以及原型驗證結果。本機分支上的原型也驗證作者不會收到 `CancelledError`。10-22 簡化協定後，host 和 driver 本來就要重寫；loop 只跑在 worker thread，不改 ADR-0053 的 GUI scheduler。本文的數量與使用紀錄來自當時未入庫的查核，程式依據是基準版的 `lib/zcu_tools/mcp/measure/{recipe,recipe_execution}.py` 與 `lib/zcu_tools/experiment/workflows/{execution,env,effects,models,clock}.py`。
