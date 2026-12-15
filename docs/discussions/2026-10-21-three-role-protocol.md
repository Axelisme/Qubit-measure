---
date: 2026-10-21
status: superseded
superseded_by:
  - docs/adr/0062-experiment-workflow.md
  - docs/adr/0075-agent-interface-layers.md
related:
  - docs/adr/0075-agent-interface-layers.md
  - docs/adr/0062-experiment-workflow.md
  - docs/discussions/2026-10-16-recipe-workflow-yield-vs-async.md
  - docs/discussions/2026-10-21-recipe-interface-redesign.md
  - docs/discussions/2026-10-21-workflow-positioning-and-hosting.md
basis:
  - "repo@2a8a67b71：recipe driver 以 RecipeStep 與 ask 驅動 generator；workflow Engine 以 RunEffect、DeviceEffect、WaitEffect 三種 effect 驅動 step"
---

# 三角色協定：Wait／Ask／Signal（已取代）

## 結論

2026-10-21，使用者選擇讓 recipe 與 workflow 共用 generator 的底層協定，區分腳本等待 runtime、腳本等待 agent，以及 agent 主動通知腳本。兩個 driver 不合併。隔天先刪除 `Signal`；整套 generator 設計也已被取代。查 workflow 如何接替 Pause／Resume 和等答狀態，見 [ADR-0062〈問題與決策〉](../adr/0062-experiment-workflow.md#問題與決策)；recipe 與 workflow 的共用介面見 [ADR-0095〈Async 協作與控制命令〉](../adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)。

## 為什麼共用協定，不合併 driver

當時已有[分開的 recipe 和 workflow 驅動方式](2026-10-16-recipe-workflow-yield-vs-async.md#兩套-generator)。作者要學兩套 yield 介面；當時 ADR-0075 所說的 L3 yield 協作也還沒有介面，前一次把它[留作 workflow 提問的未決事項](2026-10-16-recipe-workflow-yield-vs-async.md#留下的問題)。Agent 對執行中的腳本能做哪些事，也分散在各自的工具裡。

使用者說：「我心智模型是三個角色：agent/recipe/runtime，recipe等agent就是Ask，recipe等runtime就是Wait。agent主動送訊息給recipe就是signal之類的」。對 workflow，使用者裁定 Engine 底層也採 Wait／Ask，原有 effect 與作者用的 helper 放在這層之上。只給 Engine 加第四種 `Ask` effect 會留下兩套底層，helper 和底層的區別仍不清楚。

將兩個 driver 合併也未採用。兩邊啟動 operation 的方式不同，保存資料和 Pause／Resume 的責任也不同。當時只打算共用協定型別、純驅動迴圈與問答 model；後者讓 agent 用同一個 `answer` 工具。

## 當時選定的介面

| 原語 | 傳遞方向與回覆 |
| --- | --- |
| `Wait(op)` | 腳本等 runtime 的 operation 結束，取得具名的 completed／cancelled／failed 結果。 |
| `Ask(question)` | 腳本交出問題，agent 或使用者用同一個 `answer` 工具回答。 |
| `Signal(kind, payload)` | Agent 主動通知腳本；host 把訊息放入該 execution／run 的 inbox，只在 yield 邊界生效。 |

兩個 host 用不同的 operation。Recipe host 等 GUI RPC operation，[Recipe 介面草圖](2026-10-21-recipe-interface-redesign.md#參考實作)列 GUI 量測、分析、保存和詢問寫回的 helper。Workflow Engine 等 runtime acquisition、device setup 或 timer。本次方案列 `env.run()`、`env.setup_device()`、`env.wait_until()` 和 `env.ask()`；同日的[承載草圖](2026-10-21-workflow-positioning-and-hosting.md#參考形狀)把裝置設定寫作 `env.set_device()`。[Workflow 承載設計](2026-10-21-workflow-positioning-and-hosting.md#為什麼嵌入不改用-tab-跑步驟)說明一 run 一 operation、tunables revision 與 records；Engine 在協定之上也保留 Pause／Resume cursor 和 journal。`Ask` 讓 run 進入 paused 並掛上問題，Resume 送回答覆。本文沒有記 `answer` 如何找到 execution、run 或問題，也沒有記 `answer` 與 Resume 如何串接或 `Wait` 失敗結果有哪些欄位。

### 為什麼不讓腳本讀 Signal

這次用 `Signal` 具體化 [2026-10-16 對 generator 與主動訊息的限制](2026-10-16-recipe-workflow-yield-vs-async.md#結論)，以 `Ask` 補上前次留下的 workflow 提問介面。

第一版只列五種內建 kind。完整清單與其中哪些曾實際建立，見[翌日討論的查證結果](2026-10-22-workflow-single-generator.md#查證的事實)。原案由 host 統一處理：cancel 讓進行中的 `Wait` 回 cancelled，Engine 處理 pause／stop，並在邊界換上新版 tunables。使用者質疑為什麼腳本需要用迴圈讀取多筆訊息，當時選擇不開放 inbox。若日後出現作者自定 kind 的需求，方案是讓腳本按 kind 取一筆，即 `env.take_signal(kind) -> payload | None`。

## 當時未決

協定型別和純驅動迴圈預定放在 mcp 與 experiment 之下的中立模組，候選是 `zcu_tools.core` 下的一個模組，當時只定實作時要依 [ADR-0072 的通用模組定位](../adr/0072-module-boundaries.md#模組定位)確認。沒有記錄舊案的確切位置。Workflow 進入 paused 後，GUI 和 MCP 如何呈現問題與回答控件，當時都留給 UI prototype。[承載討論的未決清單](2026-10-21-workflow-positioning-and-hosting.md#留下的問題)列 GUI 的控件問題；本文沒有記原型結果。當時也還沒有作者自定 Signal kind 的使用案例。

## 後記（2026-10-22）

隔天先改成單一 generator。為什麼移除 `Signal`、取消在 driver 上要呼叫哪些方法，見[該次的 Signal 比較](2026-10-22-workflow-single-generator.md#signal)；[Workflow 形狀](2026-10-22-workflow-single-generator.md#workflow-形狀)記效應層被拿掉後的作者介面。同日稍後又改用 coroutine，見[使用者改用原生 async 的理由](2026-10-22-workflow-single-generator.md#後記2026-10-22)。
