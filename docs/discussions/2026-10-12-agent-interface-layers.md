---
date: 2026-10-12
status: active
superseded_by: null
related:
  - docs/adr/0075-agent-interface-layers.md
  - docs/discussions/2026-10-12-qca-frontend-evaluation.md
basis:
  - main@9c956097f
---

# Agent 介面分層的推導

## 結論

2026-10-12，使用者選擇把可重複的量測步驟交給 recipe 和 workflow，讓 agent 在腳本宣告需要判斷時才接手。仍保留較低層的 GUI／Notebook 入口，讓 agent 在上層做不到時能自行分步操作，但降層要說明缺少哪項能力。這次討論決定的是誰選介入點，不是後來的 async 呼叫方式；查現行分層與降層要求，見 [ADR-0075〈四層〉](../adr/0075-agent-interface-layers.md#四層)與[〈選層〉](../adr/0075-agent-interface-layers.md#選層)；當時誰選交接點的依據見[〈Agent 介入點〉](../adr/0075-agent-interface-layers.md#agent-介入點)。無人回答時如何停等，見[〈Async 協作與控制命令〉](../adr/0075-agent-interface-layers.md#async-協作與控制命令)。[CONTEXT〈Agent 介面〉](../CONTEXT.md#agent-介面)的少量參數、單次實驗都是 recipe 的早期定位，後續取捨見 [Recipe 介面重設計](2026-10-21-recipe-interface-redesign.md)。

## 考慮過的選項與比較

[QCA 兩種接法的評估](2026-10-12-qca-frontend-evaluation.md)使討論回到每步由 agent 規劃或由程式編排的問題。當時已有 measure、workflows、fluxdep 和 dispersive MCP，但各入口的定位、介入點與層間交接沒有集中說明。

當時把 QCA 理解為由 agent 決定每一步的參數、判斷和下一步，並讓 agent 看到每一步的完整資料。[QCA 實際交給模型的欄位](2026-10-12-qca-frontend-evaluation.md#qca-當時怎麼跑實驗)另有記錄；只存檔的陣列不在回覆中。當時認為這種編排降低新增實驗的成本。代價是 token、執行時間和結果隨模型變動，搬參數或換算單位也容易出錯，當時因此不把它視作可無人值守的量測方案。採用的做法由程式碼決定步驟；當時的比較認為同一份設定會得到同一串操作，不由模型臨場編排，但每個 recipe 和 workflow 都要寫好推導規則，規則沒涵蓋的異常也可能較晚被察覺。

| 當時分層 | 本 repo 的分工 | QCA 的對照 |
| --- | --- | --- |
| L0 實驗環境與硬體 | 使用者和 agent 都不能直接控制，操作經 L1 owner。 | Script 直接操作硬體，agent 另可用 shell。 |
| L1 GUI／Notebook | 儀器控制、建立實驗、完整 cfg 和實驗參數；`rpc_*`、`device_setup`、`tab_analyze` 和 `tab_interact` 都在這層。 | 與 L0 一起寫在 script。 |
| L2 recipe | 少量輸入，其餘由 recipe 推導；recipe 選何時交接。 | 沒有對應層，LLM 傳全部參數。 |
| L3 workflow／跨實驗分析 | Workflow 一次設定後跑多組實驗；fluxdep、dispersive 整合跨實驗資料。 | 每個 workflow 節點由一個 subagent 執行，跨實驗分析要臨時寫腳本。 |

當時列出的共享狀態是工作點、library、ledger 和 `data.h5`，不靠模型轉述。Ledger 在這裡指事件紀錄；沒有另定由它驅動流程。查共享狀態的分工，見 [ADR-0075〈層與層之間以共享狀態交接〉](../adr/0075-agent-interface-layers.md#層與層之間以共享狀態交接)；後來的 ledger 與量測正本分界另見 [ADR-0063〈Ledger 只作紀錄〉](../adr/0063-persistence-ownership.md#ledger-只作紀錄)。QCA 則只有 workflow context 和 LLM 記憶。

## 討論中使用者的判斷與修正

使用者最初把 L1 說成可以途中介入的多步流程，把 L2 說成只控制輸入和接受輸出的整體。使用者接著指出，recipe 的互動分析也需要中途交接。最後的區別是 L1 由 agent 決定何時介入，L2 由 recipe 在宣告處用 yield 交接。L3 workflow 當時也選 yield。

[推導規則留在各個 owner](../adr/0075-agent-interface-layers.md#自動推導的-owner)，包括 workflow、recipe 或生成初值的 GUI adapter。不抽成一份前端無關的規則，因為那會迫使三者共用定義。無人答覆時，先停在 yield 等待，不預設答案也不跳過。當時 L0 的限制只是 MEASUREMENT 角色的操作要求，不是程式驗證，需要時才另做強制機制。QCA 只供比較，使用者要求不把它寫進 ADR。

## 留下的問題

當時已有重構在做 workflow 的 yield 協作，但查閱當時的規格沒有找到向 agent 交接判斷的設計，可能要補進實作規格；引擎的 `yield from env.<effect>` 只等 runtime 的效果，不是向 agent 提問。四天後為何維持 generator、把有型別的 helper 帶到 recipe，見 [10-16 協作方案比較](2026-10-16-recipe-workflow-yield-vs-async.md)；後來為何改 async，見 [10-22 裁定](2026-10-22-workflow-single-generator.md#後記2026-10-22)。無人值守的流程可能整段停在 yield，當時的方向是用 workflow 宣告的接受度少問幾次，未另訂預設答覆。基準 `9c956097f` 的 `zcu_lab/workflows/README.md` 記載（現行版不含這個範例） `T1_fluxdep` 一點一點校準並量 T1；校準失敗或 fit 未過接受門檻時提交具名 `reason`，只有接受的 lifetime 進 history。當時還沒有等 agent 回答的接縫。
