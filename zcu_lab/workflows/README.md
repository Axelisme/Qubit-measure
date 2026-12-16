**讀者：** lab-author。選擇 workflow，查找註冊、取數、保存與離線匯出的作者入口。

# 量測 workflows

[`zcu_lab.workflows.registry.build_registry`](registry.py) 將 `workflow.py` 的定義和 `form.py` 的 attachment 配對，由 [Lab 組合根](../README.md#lab-組裝與註冊)交給 Measure。`common/` 放共享校準、取數、表單與保存工具，不放各 workflow 專用的科學流程。

| Workflow | 用途與入口 |
| --- | --- |
| `coherence_fluxdep` | [Coherence](definitions.md#coherence) 逐 flux 點重新校準並量 T1、Ramsey 與 Hahn echo，也可存 GE 原始資料。 |
| `mist_fluxdep` | [MIST](definitions.md#mist-與-overnight) 逐 flux 點校準並掃 disturbance gain。 |
| `overnight` | [Overnight](definitions.md#mist-與-overnight) 固定 flux，按輪量 T1 與 Hahn echo。 |
| `overnight_mux` | [Overnight Mux](definitions.md#mist-與-overnight) 先同時量各 participant 的 T1，再同時量 Echo；不設 flux 或執行校準。 |

[Workflow forms](forms.md) 說明 Start 如何捕捉來源、Form attachment 如何送 Plan 及 Tunables。[校準與 point 規則](definitions.md#獨立校準與-point)說明失敗如何恢復、哪些 pulse 可用於下游，以及哪些 fit 可進 history。

## 撰寫 async workflow

1. 用 `@workflow(name, description)` 宣告 async 函式，接 `WorkflowEnv[C]`、frozen Plan 和 `Live[Tunables]`。Plan 與 Tunables 都拒絕額外欄位。Stage 開始時從 `tun.current` 取一次該段需要的子 model，將設定直接傳入 helper，不在執行中反覆取值。表單接法見 [Workflow forms](forms.md#catalog-與-coherence-forms)。
2. 在 workflow 的同步 `run_<exp>(cfg, *, context, retry)` 寫 program 和取數。共享的 T1／Echo 入口見 [`common.lifetime_acquire`](common/lifetime_acquire.py)，共享校準見 [`common.calibration_acquire`](common/calibration_acquire.py)。各 stage 從 accepted settings 取 retry，用 `functools.partial` 綁定，再交給 `run_core` 或 [`acquire_saved`](common/stages.py)；helper 交給 `RunOptions`，不改 core cfg。無 retry 的 GE 見 [`coherence_fluxdep.acquire.run_ge`](coherence_fluxdep/acquire.py)。
3. 沿用 core 的 Cfg、Result 和 `AXES_SPEC` 保存 native，不實例化 core Exp 或呼叫它的 run／analyze。把 `Completed.value` 的 RunRecord 和 `Completed.facts` 交給 saver，帶同次 snapshot 與 scope identity，不另抓 evidence。完整取數接法與保存欄位見 [Native、裝置與前端邊界](definitions.md#native裝置與前端邊界)及[取數教學](../tutorial/05-workflow.md#用-scope-執行-workflow-取數)。
4. 逐點先建立 point record，主迴圈收到 stage 結果再填欄位、更新 accepted history。在 `finally` 同步提交一次，不 `await`，不吞例外或改寫終態。完整寫法見[逐點 record 教學](../tutorial/05-workflow.md#每點先建-record再逐步填入)；scope 的目錄、operation facts 和提交順序見 [ADR-0062](../../docs/adr/0062-experiment-workflow.md)。

合作取消返回的 `Completed` 仍是交付結果。先保存 raw，再由 workflow 依 `facts.stopped` 把這次取數視為 partial；這個 bit 只表示本 operation 被停止，不代表框架判定資料不完整。Partial 不擬合、不進 accepted history。Acquisition 例外原樣傳遞，分析中可處理的 `Failed` 由 caller 記失敗原因。根 Stop、子 scope 取消、await 和 Ask 的適用範圍見 [ADR-0095〈Async 協作與控制命令〉](../../docs/adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)；恢復方式見[作者教學](../tutorial/05-workflow.md#作者決定如何恢復失敗)。要改量測範圍或從歷史初始化，開新 Run，由作者讀 commits 並初始化 history，不要求框架回退步驟。

## 逐輪趨勢圖只畫點與誤差棒

**規則。** 每輪估計值用實心點，誤差棒取同一筆紀錄的不確定度；沒有誤差就只畫點。每輪採用的設定值用空心點。缺值留空，兩類點都不連線、不用階梯。各輪是獨立估計，輪與輪之間沒有取數。這套規則不套用單輪原始衰減、fit 或 heatmap，逐點誤差棒依[實驗圖規則 R11](../v2/figure-style.md#r11一維資料的逐點誤差棒)。

**依據。** 使用者 2026-12-03 裁定。見[逐輪趨勢圖的取捨](../../docs/discussions/2026-12-03-workflow-trend-errorbars.md)。

趨勢圖留在 `env.plots`，不要用 `operation/` 作圖名開頭。Operation 圖只供即時呈現；要存 PNG，依結果重畫後使用 workflow 的 Plots。查[各 workflow 圖與保存時點](definitions.md#獨立-run-轉換)及 [Measure 的圖磚呈現](../../lib/zcu_tools/gui/app/measure/README.md#figure-presentation)，不要用 GUI 圖磚尺寸當成 PNG 的尺寸契約。

## 每點 sample 與重新匯出

Coherence 與 Overnight 類先 commit，再向 entry 的 component record table 追加 sample。失敗時保留已提交點，可離線補寫。逐點與逐輪的 row、key、失敗處理及重匯出的 latest-wins 規則見 [獨立 Run 轉換](definitions.md#獨立-run-轉換)。Headless Plan 若沒有 `result_path` 不會自動追加；手動匯出使用指定的目的地，不回寫 manifest 裡的舊路徑。

選對 `export` 模組，傳入 Run 的 **metadata 目錄** 而不是 data root。把 `run_metadata`、`entry_result` 設成既有 Run 的 metadata 路徑和目的 entry 的 Result 路徑；以下以 Coherence 的 sample 匯出為例。確認工具回報寫入目的地及狀態，失敗時查回報的來源或目的路徑。

```bash
uv run --directory "$PWD" --no-sync -- python -m zcu_lab.workflows.coherence_fluxdep.export "$run_metadata" --result "$entry_result"
```

Overnight 與 Overnight Mux 各用自己的 `export`，只接 `--result`。要轉 Labber，用 [Coherence 或 MIST 的 `--database` 入口](definitions.md#獨立-run-轉換)。框架不挑科學欄位或重擬合，獨立 converter 的責任見 [ADR-0062〈獨立 Workflow 轉換工具〉](../../docs/adr/0062-experiment-workflow.md#獨立-workflow-轉換工具)。

Sample 的 `flux_frame` 來自 Start 固定 capture，與最後一份已保存 acquisition 的 `devices` 配對。不要在重新匯出時讀目前 point 或裝置。Headless caller 仍要傳出當時的 frame；缺 frame 的 manifest 不補造校準，未校準可明傳 `{offset: null, period: {}}`。物理座標及 record 的分工見 [ADR-0082〈Record 與分析〉](../../docs/adr/0082-component-flux-frame.md#record-與分析)；複製 capture 與驗 snapshot 的 helper 見 [Lab 的 flux record 接縫](../v2/support/measure/README.md#fluxdep-writeback)。

## Run 摘要

Workflow 正常 return 的 [`RunSummary`](common/summary.py) 由框架寫入 metadata root 的 `summary.json`。Stop 或錯誤中止時，即使已有逐點 commits，也不產生摘要。`workflow_records` 回傳 commits，不含摘要；離線用 [`saved_run.read_summary`](../../lib/zcu_tools/experiment/workflows/saved_run.py) 讀 metadata root。要解讀計數、耗時或各 qubit 的 lifetime 統計，見 [Run 摘要契約](definitions.md#run-摘要)。
