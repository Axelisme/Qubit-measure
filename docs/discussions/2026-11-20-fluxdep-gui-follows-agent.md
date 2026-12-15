---
date: 2026-11-20
status: superseded
superseded_by: ../adr/0075-agent-interface-layers.md
related:
  - 2026-10-12-fluxdep-mcp-design.md
  - ../adr/0075-agent-interface-layers.md
basis:
  repo:
    main: 7fe0aa5eb
---

# Fluxdep GUI 跟隨 agent 操作（已取代）

## 結論

2026-11-20，使用者選擇讓 fluxdep GUI 隨 agent 成功的非唯讀命令切換譜、主頁與階段，不轉移控制權。2026-12-12 改成經檔案交接的腳本分析，不再控制分析 GUI。撤除理由見 [ADR-0075〈L3 跨實驗整合分析〉](../adr/0075-agent-interface-layers.md#l3-跨實驗整合分析)，不是舊頁面切換規格。

## 為什麼跟到主頁

2026-11-20 試跑時，使用者回報看不到 agent 正在做什麼。當時只有新建或更新 Align／Sample 草稿才切換選中的譜。從不切換 Spectra／Fit 主頁，要先停在 Fit 才看得到 Filter 或 Search；載入、還原、移除、未編輯的 Finish／Cancel、擬合完成和匯出也不會帶畫面跟過去。

2026-10-13 的 `8f8e389db` 由 agent 採用了「active 變更、picker、Filter 和等待中的 search 都更新目標頁但不切頁」，未經使用者覆核。它與當時 ADR-0075〈Tool 即意圖〉的「顯示跟隨操作對象」不一致；該節已退役。使用者 2026-10-14 又確定保留主視窗的 tab 跟隨。主視窗跟隨和不替 agent 移動 dialog 焦點的共通決策，可查 [ADR-0075〈不遷就 GUI 的操作方式〉](../adr/0075-agent-interface-layers.md#不遷就-gui-的操作方式)；這不是 fluxdep 舊命令的對照表。

本次選主頁、階段和譜都跟隨，沿用 [10-12 設計把 active 譜當作顯示狀態的取捨](2026-10-12-fluxdep-mcp-design.md#當時選定的-gui-與工具行為)。只切譜與階段，另加提示列和「前往」按鈕，還是要使用者找到 agent 所在主頁再按一次；若在全跟隨上再加固定畫面開關，就要維護另一個位置，估計約是全跟隨的兩倍實作量，試跑沒有該需求。只跟隨編輯或擬合也沒選，會漏掉換譜和匯出。

## 當時的切換結果

成功的非唯讀命令會跟隨，包含未編輯就送出的 Finish 或 Cancel；唯讀命令不切換。顯示跟隨不轉移控制權；[單一 holder 是前案](2026-10-12-fluxdep-mcp-design.md#當時選定的-gui-與工具行為)。Agent 依命令的目標決定畫面，當時定了四個細節：移除當前譜會清空選取，不替人挑下一張；還原選清單第一張；搜尋成功後切到 Show；`project.setup` 只更新一直可見的專案標頭，不切頁。基準後實作的對照如下；此處的命令是 GUI 的 RPC，不是 10-12 規劃的 MCP 工具。

| 當時的 RPC | 畫面 |
| --- | --- |
| `spectrum.load`、`spectrum.load_processed` | Spectra，顯示新譜或還原清單第一張的已發布預覽。 |
| `spectrum.remove`、`export.spectrums` | Spectra。移除當前譜時清空，不另選；匯出不改選取。 |
| `spectrum.interactive.open`／`command` | Spectra，選命令指定的譜並顯示其 Align／Sample picker。Finish 或 Cancel 後顯示已發布預覽。 |
| `selection.interactive.open`／`command` | Fit 的 Filter，包含 Finish 或 Cancel。 |
| `fit.set_params`、`fit.search`、`operation.cancel`（搜尋） | Fit 的 Search。接受搜尋命令即跟隨，不等結果；搜尋成功才顯示 Show，失敗或取消不轉 Show。 |
| `fit.export_params` | Fit 的 Show。 |

原調查工作檔未入庫。調查版為 `7fe0aa5eb`，不包含完整命令對照；表格可在 Git 的 `2fd4526c5` 核對；當時的位置是 `lib/zcu_tools/gui/app/fluxdep/README.md`〈跟隨遠端操作〉。
