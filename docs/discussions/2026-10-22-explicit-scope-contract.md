---
date: 2026-10-22
status: active
superseded_by: null
related:
  - docs/adr/0075-agent-interface-layers.md
  - docs/adr/0069-experiment-core-and-frontends.md
  - docs/adr/0062-experiment-workflow.md
  - docs/discussions/2026-10-22-workflow-single-generator.md
  - lib/zcu_tools/experiment/README.md
basis:
  - "repo@8c8f48b54 加上當日未 land 的 workflow-single-generator 與 interrupt-scopes integration：scope 樹已有 child token、label 六種、active_child 登記、cancel(scope) 選擇器，iteration token 在 commit 時換新，commit 目錄由 env.commit_dirs() 配置"
  - "原始工作檔（map 決定 0427、0433、0447、0466、0467、0472）未入庫，結論與必要事實寫在本文"
---

# 中斷 scope 成為顯式的 core 契約

## 結論

2026-10-22，使用者選擇讓 core 實驗、workflow 和 recipe 共用 experiment 層的 `Scope`。作者顯式傳入 scope，並用 `with` 或 `for` 決定子 scope 壽命，不依賴隱式的「目前 scope」。這份紀錄仍保留 scope 由作者顯式傳入的取捨，不是舊 Scope API、停止回傳或路徑匹配的現行規格。根取消與下層交付的現行分界見 [ADR-0095〈顯式 Scope 與取消出口〉](../adr/0095-workflow-recipe-cooperation.md#顯式-scope-與取消出口)，路徑和消歧義見[〈路徑選擇器與跨 process 投影〉](../adr/0095-workflow-recipe-cooperation.md#路徑選擇器與跨-process-投影)。

## 為什麼改邊界

當日稍早由 host 管理 scope 樹；[子 token 的繼承與當日回傳草案另見後記](2026-10-22-workflow-single-generator.md#後記2026-10-22)。本篇的比較基準還在 commit 時換 iteration token，並靠登記最新建立的 child 決定 `active_path`。作者若 `continue` 跳過 commit，下一趟會繼承已停止的 token；直接把上層 token 傳給下層，也會無聲地繞過想要的 scope。Recipe 當時以例外停根腳本，workflow 卻在各 await 回 partial 到作者自己 return。

使用者要求 scope 有明確作用域。由 commit 換 token 改動最小，但 `continue`、`break` 和例外都可能繞過它。`async with env.iteration()` 有語法保證，使用者仍認為用原生 `for` 更直覺。作者可用 `for item, iteration in zip(items, env.iterations())`，next 釋放上一趟；當時設計由 generator close 收尾，釋放最後一趟。呼叫端離開迴圈後若仍保留 generator，現行關閉責任見 [Workflow〈顯式 Scope 與生命週期〉](../../lib/zcu_tools/experiment/workflows/README.md#顯式-scope-與生命週期)；自訂範圍則用 `with env.scope(label) as s`。例如 helper 明收 `iteration`：`await run_t1(iteration, cfg)`。

## 當時的 Scope 與交付

- Experiment 層的 `Scope` 有往下傳的 `stop` bit、作者看的布林值 `cancelled`、context manager `child(label)`、`dir`、可選填 `name=` 的 `run`／`call`、`setup_device`、`wait_until` 和 `commit`。根在 `env`；`RunContext.scope` 取代 `cancel_signal`。Core 認識 Scope 是為了讓 Schedule 能自行建立 schedule child；acquire 再建 acquire child；device、clock、program builder 仍只收 bit，無需理解 workflow。
- 當日的下層取消表示「我正在等的工作被打斷」，從同一出口回 `Completed(partial_result=True)` 或 `Failed`；根取消表示「我被中斷」，在下一個 await 拋 `ScriptCancelled`，跑 `finally`，從錯誤處理出口交付 cancelled 終態。前者適用 iteration、operation、schedule、acquire 和作者自定層。本文未記何時回 `Completed`、何時回 `Failed`。
- 作者在量測之間檢查 `iteration.cancelled` 來提早結束。一趟先建可變 record 再逐步填，commit 時才 dump snapshot；原因用與動詞、ack 同字的 `cancelled`，iteration record 的後果用 `status="skipped"`，不拿 `skipped` 表示各層被取消。用 `Completed | Failed` 加 `isinstance` 收窄型別，不改成使 `.value` 成為 Optional 的 failed 旗標。使用者認為 `match` 更糟。

## 當時的路徑與目錄

使用者為了方便 agent 辨識，曾提議把 `script` 改叫 `workflow#<workflow名>`，也希望保存目錄跟隨 scope 巢狀層級而非綁 iteration。根用 `workflow:<名>` 或 `recipe:<名>`，無序號。例子有 `iteration#N`、`operation:<name>#N`、`schedule#N`、`acquire#N` 和作者的 `<label>#N`。Operation 的 `name=` 由呼叫端選填，由 lab helper 填；反射 callable 不用填名，卻可能得到 `<lambda>` 等難辨的名稱，因此沒採用。選擇器用 kind、`kind#N` 或 `operation:<name>`，同層有同名活動 scope 時要用序號。

根目錄是 run 目錄，子目錄按層放 `<label>-<seq:06d>`。`scope.commit(record)` 每個 scope 一次，`record.json` 寫到自己的 `scope.dir`，reader 走目錄樹再依 commit 序號排序。

## 當時未決

同層重名時 ambiguous 回覆的形狀未定。本文列了命名與重名的區分方式，未列完整的全路徑匹配與計數規則；基準中的六種 label 也未逐一列名。GUI 單次量測以 `run` 為根，當日設計視為 operation 層，error／partial 到此為止；待確認 `raise_if_error` 不變。預計將 lab 約 60 個 core.run 用腳本從 `stop=` 換成 `scope=`，不改實驗邏輯。依據見 frontmatter 所列的當日基準與未入庫工作檔；現行前端何時發布回傳結果、何時傳播錯誤，見 [ADR-0069〈核心與前端〉](../adr/0069-experiment-core-and-frontends.md#核心與前端)，不是舊 `raise_if_error` 的查核結果。

若查現行的 recipe 與 workflow 腳本，兩者共用的 Scope API 見 [Experiment〈Shared async script host〉](../../lib/zcu_tools/experiment/README.md#shared-async-script-host)；整次 workflow run 的[對外 operation](../adr/0062-experiment-workflow.md#一個-run-的-operation)和[每輪目錄及提交的權威來源](../adr/0062-experiment-workflow.md#iteration-目錄與保存責任)則由 ADR-0062 說明。
