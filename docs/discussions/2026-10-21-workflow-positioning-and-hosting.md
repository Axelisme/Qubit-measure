---
date: 2026-10-21
status: active
superseded_by: null
related:
  - docs/adr/0075-agent-interface-layers.md
  - docs/adr/0062-experiment-workflow.md
  - docs/adr/0063-persistence-ownership.md
  - docs/adr/0072-module-boundaries.md
  - docs/discussions/2026-10-21-three-role-protocol.md
  - docs/discussions/2026-10-21-recipe-interface-redesign.md
  - lib/zcu_tools/gui/app/measure/README.md
  - zcu_lab/workflows/README.md
basis:
  - "repo@2a8a67b71：workflows 為獨立 app（scripts/run_workflows_gui.py），coherence_fluxdep 約 2,000 行，workflows/common/acquire.py 五個 run_* 自建 pulse sequence"
  - "workflow 經 adapter Form 組 cfg 的 feasibility prototype 為研究工作檔，未入庫；結果：T1 的 37 個 cfg 葉全等、兩路 acquisition IQ digest 相同、fit 差 0"
---

# Workflow 定位、承載與執行基底

## 結論

2026-10-21，使用者選擇讓 measure-gui 承載 workflow，兩者在同一 GUI 程序共用 session 和 RUN lease，也由同一套 Measure MCP 入口操作，不是把 MCP server 搬進 GUI 程序。Workflow 仍由 Engine 跑實驗，不改走 measure tab。Workflow 專用 acquisition helper 留在用到的實驗目錄。這次的承載分工留下來；當時的 helper 位置、舊 launcher、Wait／Ask／Signal 和 Pause／Resume 後來都被取代。接替方式見[後記](#後記)。

## 為什麼嵌入，不改用 tab 跑步驟

當時 adapter、startup、recipe、workflow step 和 Notebook 五種定義形狀相近；adapter Form、workflow step 與 Notebook 各組一份 cfg。獨立 workflows app 和 measure-gui 各有 GUI、MCP 和 live 圖。Workflow 的 `acquire.py` 重寫 core 的 pulse sequence，兩邊的脈衝未保證相同。

獨立 app 的實質好處是 Engine 的 run 語意與無頭執行，不必靠程序隔離維持。嵌入既有可嵌入的 `WorkflowWindow` 可以合併入口，同時保留每個 workflow run 對外用一個 operation 追蹤（不是每次取數的 operation）、當時的 Pause／Resume、tunables revision、records 與無人值守。當時的方案保留 `run_workflows_gui.py` 作無頭或備用入口。當時認為程序隔離只在兩個 GUI 同時操作同一台硬體時有意義。嵌入仍有重複 cfg 與兩套圖。若讓步驟走 measure tab，則能共用 cfg、圖和 MCP，但會把無人值守綁到 tab 與 session，Engine 也得改寫，原有執行責任只剩 Pause／Resume。只用 Form 組 cfg 不解決兩個 app 並存。

使用者說 workflow 原有自己的語法，是為了讓 UI 及時顯示已累積的訊息，並容許人和 agent 中途介入。這次要統一作者與使用者的認知及慣例，而不是合併所有能力。[Recipe 的多 tab 定位](2026-10-21-recipe-interface-redesign.md#結論)是另一個入口；workflow 使用自己的 runtime，不能把 [L1 的 tab 操作與 L3 的 runtime](../adr/0075-agent-interface-layers.md#四層)硬合成 ctx／session／env 共用物件。兩邊都用 pydantic `FormModel` 宣告輸入；當時共用的[三角色協定](2026-10-21-three-role-protocol.md)後來已退役。

## 為什麼 helper 跟實驗放在一起

原先考慮由 adapter Form 無頭組 cfg 再走 `core.run`，並以 T1 原型比較 workflow 手組 cfg 和 Form 求值。兩邊 37 個 cfg 葉全等，acquisition 的 IQ digest 相同，fit 差為 0。兩路結果相同，經 Form 沒有改善結果，還得多做 workflow 不需要的 Form capture 預設；還要跨過 `workflow-science-no-frontends` 禁止科學層 import GUI 的限制。當時估計 typed capability 要 80–160 行，或改置中立 owner 要 200–400 行。原型未入庫。

使用者認為 workflow 和用到的具體實驗高度耦合，尤其是畫圖。因此不採用 `env.run(core.run, cfg)`；core 的通用流程也不適合承載 workflow 的分析政策。也不讓 adapter analysis 當唯一 owner：兩邊的 T1 需求可能各自改變，統一會迫使 adapter 接 workflow 私有參數。讓 helper 呼叫共用 `sequence.py` 則讓 core 多公開一個函式，遇不同序列仍要各寫。使用者接受同一實驗目錄的 core 和 helper 各保有一份 sequence，以目錄為維護單位。

最後定在用到的 freq、len_rabi、ro landscape、t1、t2echo 旁加 `workflow_helper.py`，不對所有實驗加檔。Workflow 不走 adapter Form、core.run 或 adapter analysis。共用 cfg model、result 型別和原已共用的 `signal2real`、fit kernel，圖、分析政策與接受門檻各自負責。當時 workflow 的 Ramsey normalization／polarity、Echo 保留首點、LenRabi 的 `decay=False, fit_phase=True` 就是各自的政策。

## 參考形狀

當時的 `coherence_fluxdep` 草圖仍由 `@workflow` 指定 plan、tunables 和 init，step 回 `Step[CoherenceState, CoherencePoint]`。索引存在 state，用來讀不可變的 plan，不用 `remaining.pop()` 消耗清單；沒有下一點就回 Done。以 `yield from env.set_device(...)` 做等待，再校頻率與 Rabi；`calibrate_rabi` 假設頻率已驗收。這是 workflow helper 的契約，不強加到 core 與 adapter。若結果有歧義，`yield from env.ask(RabiChoice(...))` 使 run 進 paused，拿答案後按 index 選。這是參考草圖的提問形狀，不是現行 Ask。

接著組 T1 cfg，包括 tunables、校準值和歷史猜測；`yield from env.run(run_t1, cfg, live=plot_t1.update)` 等取數。當時的 `run_t1` 預定放在 `zcu_lab/v2/twotone/time_domain/t1/workflow_helper.py`。Workflow 將 T1 與 `plan.snapshot` 存到 iteration 的 `t1.h5`，前進索引，回 `Next(record=CoherencePoint(...))`。通過門檻才填入 `t1`，否則為 `None`。

## 留下的問題

- Workflow 介面做同級 tab 容器或 dock 待 UI prototype；不進只認 adapter Run／Analysis／Save pane 的 `State.tabs`。
- 共用 RUN lease 如何對接 `global_run_active`，以及合併的 MCP status 如何報 tab operation 和 workflow run，當時未定。
- Ask 進 paused 的呈現和答覆控件，以及是否將五個 `run_*` 的 provenance／evidence 樣板抽成 workflow 內部 helper，當時未定。

現行 run 的 operation 與 lease 見 [ADR-0062〈一個 Run 的 Operation〉](../adr/0062-experiment-workflow.md#一個-run-的-operation)。宿主和共用 gate 見 [Measure〈Workflow hosting〉](../../lib/zcu_tools/gui/app/measure/README.md#workflow-hosting)，workflow status 回覆見 [Measure MCP〈Workflow tools〉](../../lib/zcu_tools/mcp/measure/operations.md#workflow-tools)。現行文件沒有記舊 `global_run_active` 的去向。多 tab 容器、切換按鈕與 Ask 子頁的取捨見 [ADR-0067〈Workflow 嵌入 Measure〉](../adr/0067-gui-application.md#workflow-嵌入-measure)。保存 owner 見 [ADR-0063〈保存目的與 owner〉](../adr/0063-persistence-ownership.md#保存目的與-owner)；每輪目錄和作者的保存責任見 [ADR-0062〈Iteration 目錄與保存責任〉](../adr/0062-experiment-workflow.md#iteration-目錄與保存責任)。原型的 parity 與搬遷估計來自以基準 commit 為底的未入庫研究檔。當時的安排是按本文更新 ADR-0075 的定位段與 ADR-0062 的 effect 段；實作尚待落檔。

## 後記

- 使用者同日允許移植或刪除舊 workflow GUI／MCP。後來移除了這兩個入口和舊 launcher，不經 Qt pane 的 workflow 操作改由 Measure facet 提供。見 [ADR-0068〈Workflow 使用同一 measure owner〉](../adr/0068-remote-transport.md#workflow-使用同一-measure-owner)。
- 當時把 helper 放在實驗目錄的做法被取代：專屬 helper 移回各 workflow，共用的放 `zcu_lab/workflows/common/`。11-01 的搬遷依據見 [ADR-0072〈使用者元件與模擬環境的放置〉](../adr/0072-module-boundaries.md#使用者元件與模擬環境的放置)的〈邊界〉與〈依據〉；共用 T1 helper 的現行位置和用法見 [lab workflow README〈撰寫 async workflow〉](../../zcu_lab/workflows/README.md#撰寫-async-workflow)。
- 舊三角色協定與 Pause／Resume 已退役，接替方式見 [ADR-0095〈Async 協作與控制命令〉](../adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)和 [ADR-0062〈問題與決策〉](../adr/0062-experiment-workflow.md#問題與決策)。
