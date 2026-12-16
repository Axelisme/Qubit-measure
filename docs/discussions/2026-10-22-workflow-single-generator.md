---
date: 2026-10-22
status: superseded
superseded_by:
  - docs/adr/0062-experiment-workflow.md
  - docs/adr/0075-agent-interface-layers.md
related:
  - docs/adr/0062-experiment-workflow.md
  - docs/adr/0075-agent-interface-layers.md
  - docs/discussions/2026-10-16-recipe-workflow-yield-vs-async.md
  - docs/discussions/2026-10-21-three-role-protocol.md
  - docs/discussions/2026-10-21-recipe-interface-redesign.md
  - lib/zcu_tools/experiment/workflows/README.md
basis:
  - "repo@eb8b57ac3：workflow 為 step 函式模型（init／Next／Done／Aborted），Engine 以 ScriptDriver 推進，Effect 包成 Wait；recipe 新路徑以 Wait／Ask／Signal 協定驅動，便利層尚未實作"
  - "使用紀錄引自 2026-10-16 討論：主動介入只有一次 cancel，Pause、tunables、finish_early 無使用紀錄"
---

# Workflow 改為單一 generator：取消、Signal、step 模型與回退（已取代）

## 結論

2026-10-22，使用者先選讓 recipe、workflow 都寫成一個 generator，而不是讓 Engine 反覆呼叫 workflow step。Recipe 根取消由 host 收尾；移除五種裡只實際用到 `cancel` 的 Signal 型別；workflow 暫停只打斷當時的 operation；回退則開新 run。同日稍後，使用者又改選原生 async，見本文後記。接替的契約在 [ADR-0095〈Async 協作與控制命令〉](../adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)，根與下層取消詳見[〈顯式 Scope 與取消出口〉](../adr/0095-workflow-recipe-cooperation.md#顯式-scope-與取消出口)。[ADR-0062〈問題與決策〉](../adr/0062-experiment-workflow.md#問題與決策)交代 Pause／Resume 的移除與以保存紀錄開新 run 的做法。

## 查證的事實

新 recipe 協定落地後，審查發現取消沒有遵循當時 ADR-0075 將具名 cancelled 結果交作者的做法。Advisor 先恢復這項行為，再提議加 `on_cancel` 讓預設更短。使用者要求先查作者怎麼處理取消、失敗和提早停。更早的使用查核見[唯一一次主動 cancel 與部分結果](2026-10-16-recipe-workflow-yield-vs-async.md#主動訊息的三種時機)。

- [前一天的 recipe 取消統計與具名結果取捨](2026-10-21-recipe-interface-redesign.md#驅動與便利層)顯示作者沒有另用取消結果。本次另外查到 workflow 當天前沒有 `Cancelled`；為配合具名結果加的九處 guard 把它與 `Failed` 走同一分支，Engine 留下 acquire 的部分資料。
- 五個 Signal kind 只真的建立了 `cancel`，在 recipe host 兩處和 Engine 一處。`finish_early` 設在 Run；`pause`、`stop` 靠 lifecycle 與 `StopSignal`；`tunables_apply` 靠 revision 快照。沒有 host 傳 `on_signal`。
- Recipe 用 Event、workflow 用 `StopSignal` 跨執行緒打斷目前的 Wait。`cancel` Signal 讓 driver 進取消模式；在同一執行緒的 yield 邊界由 driver 決定交付內容。Signal 不負責打斷工作。
- Step 模型只為 Pause 丟掉當前 step，Resume 以新 tunables 重跑。Journal 沒承諾崩潰續跑，cursor 不為重啟保存。Lab workflow 不用 `Aborted`，GUI 不讀 `RunStatus.state`。Coherence step 約 140 行，約半數在 state、索引與重畫 summary。

## Recipe 取消

使用者選 host 直接 close generator，`finally` 仍執行。回覆為 `RecipeOutcome(status="cancelled", report=None, runs=[...])`，runs 由便利層在 yield 邊界記。沒選作者逐個 yield 檢查 `result.cancelled`，即使 sticky cancel 能處理漏寫；也沒選讓 `@recipe(on_cancel=...)` 預設 close、需要才宣告 handle，因沒有人用取消結果做額外處理。

Workflow 暫留 `Cancelled` 併入已有的 Failed guard，只多九處 tuple 項；recipe 的失敗是 raise，額外的取消分支才純粹重複。當時的 `finish_early` 不屬根取消，本來要讓待中的 Wait 以 completed 回來，讓後續照常跑；當時只有舊 recipe 路徑支援，新路徑尚未接上這個 stub，原留給便利層遷移。

### Signal

使用者認為 `tunables_apply`、`cancel`、`stop` 等 Signal 多餘，選先試刪除整個型別。作者面只留 Wait、Ask 和 return，控制命令由 host 處理。Driver 用 `cancel()` 供 workflow、`close()` 供 recipe 或 teardown；打斷工作用的跨執行緒機制不變。只留一個 cancel kind 不如方法；保留 inbox 預留主動訊息也不划算。若將來需要在腳本選定點接資料，評估 [10-16 留下的 `env.receive(Model)`](2026-10-16-recipe-workflow-yield-vs-async.md#留下的問題)。

### Workflow 形狀

簡化的 coherence 流程是設 flux、校頻率、量 T1、記錄。Step 版當時比較是 step 版最短 19 行，另要 State dataclass、init、Next／Done；generator 版 11 行，另要 Summary。實際 coherence 估約 140 行對 70 行。選 generator 的主要理由是作者按執行順序讀，不必推測下次如何用目前的 state。

當時定 Pause 立即打斷 operation，Resume 重跑該 operation，而不是等到下一個 yield，否則長 acquisition 會先跑完。`env.run(E, lambda: build(plan, tun.current))` 可重跑時讀新 tunables。舊 `env.run` 成為有型別 helper 的理由見 [ADR-0062〈Capability 與 driver limits〉](../adr/0062-experiment-workflow.md#capability-與-driver-limits)。`tun.current` 取代每個 step 開頭的快照，`record.json` 記該 iteration 讀到的 revision。刪除三種 Effect 型別，env helper 直接 yield Wait／Ask；作者用 `yield from env.commit(record)` 取代 `Next(record, state)`。這次比較沒有補定[舊三角色協定所留的 Resume 送答提案](2026-10-21-three-role-protocol.md#當時選定的介面)。現行 Ask 的停等與答覆不採 Resume，見 [Workflow〈Ask 與顯示〉](../../lib/zcu_tools/experiment/workflows/README.md#ask-與顯示)。

## 重做與回退

整點重做不再由 Engine 提供，使用者選由作者寫 Ask 迴圈；回到過去某點則以新 run 重跑一段 plan，從上一個 run 用 `saved_run` 讀 histories 初值。估計作者多約十行，Engine 不改、舊紀錄不改。沒有選每點序列化 step state，因每個 workflow 都得加樣板，原 Engine 也沒存；沒有選重播 generator journal，因每種 Result 要有精確 typed codec。若日後要回退或崩潰續跑，再評估重播；generator 本身不阻擋。

## 後記（2026-10-22）

原本 `cancel`／`stop` 只結束整個腳本。同日稍後先把停止目標拆為動態 scope 樹，以 `cancel(scope)` 取代獨立的 `finish_early` 工具；子 token 繼承父 token 的停止，初案的交付帶 cancelled 狀態及部分結果。如何改用顯式邊界、區分根取消與下層交付，見[顯式 Scope 討論](2026-10-22-explicit-scope-contract.md)。

同日的討論另外定下下列改動；未入庫的細部變更沒有完整順序可核對。該版草案的取消交付一律用 `Completed(result, partial_result=True)`，不用 `Failed("cancelled")`；Failed 表示沒拿到目標結果但系統仍可信。`env.run` 只收組好的 cfg，`env.call(fn)` 當唯一工作原語。使用者選 `async def`／`await`，因使用者認為原生 Python 語法比框架自定的 yield 協定容易上手；asyncio 只排程，取消仍靠 scope token。這次改作者語法，不改前述協作語意。現行根／下層的取消結果見 [ADR-0095](../adr/0095-workflow-recipe-cooperation.md#顯式-scope-與取消出口)，operation 如何追蹤整次 run 見 [ADR-0062](../adr/0062-experiment-workflow.md#一個-run-的-operation)，不能把這份當日草案當現行規格。

未入庫的原型通過八項情境：取消與 child 繼承、Pause 重跑不重複交付、Ask 與 worker finally、意外錯誤使 run 失敗、預期失敗作為資料、關閉時 drain loop 與 executor、drain 期間 Stop 不被 Pause 復活，以及三輪示範 workflow。本機原型分支於 2026-10-25 刪除。正文的統計出自當時未入庫的查核；程式依據是基準版的 `lib/zcu_tools/experiment/script_driver.py`、`experiment/workflows/execution.py`、`mcp/measure/script_recipe_execution.py` 及 lab 的 workflows 和 recipes。
