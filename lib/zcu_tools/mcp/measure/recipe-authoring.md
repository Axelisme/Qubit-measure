**讀者：** lab-author、framework-dev。編寫 Recipe，查欄位操作、取消與保存責任。

# Recipe 作者契約

執行現成檔案或查工具回覆時，讀 [Recipe 與 execution](execution.md)。

## 作者 API

`recipe_api.py` 是作者的公開入口。`@recipe(name, description)` 宣告
`async def (session: RecipeSession, inputs: Inputs) -> Report`，
Inputs 與 Report 是作者選擇的 `BaseModel`，可分別繼承 `RecipeInputs` 與 `RecipeReport`。
檔案把裝飾後的宣告指定給 `DEFINITION`。
框架推導 inputs schema，不另維護手寫 schema、SummaryParameter 或 SummaryEstimate 宣告。
Recipe inputs 只由 pydantic 驗證，不渲染 GUI Form。
Adapter tab 的 Form 仍由 GUI owner 產生與驗證。

宣告可省略欄位、target、reuse_tab_id 和 overrides 時，讀[共用輸入與自訂步驟](execution.md#共用輸入與自訂步驟)。

Lab 作者的 await 邊界與檢查入口見 [recipe 作者契約](../../../../zcu_lab/recipes/README.md#作者可呼叫的操作)。

## 讀寫草稿

`session.open_tab(adapter, target=..., reuse=...)` 開 tab 或驗證 reuse，再 Reset 捕捉來源。
target 是 alias 到 concrete target 的 mapping，例如 `{"qubit": inputs.target}`。
省略、KEEP 或 null 的 mapping 項目保留全域 alias，只對這次 Reset 生效。
reuse 是 idle matching tab ID；省略、KEEP 或 null 開新 tab。
Recipe 不自動選重用 tab，也不自動關閉 tab；關閉用 `tab_close`。

`tab.read_parameter(path, missing_ok=False)` 讀 tab 固定 Open／Reset 的參數，例如 `$qubit.freq`。
缺葉拋 `GuiRpcError(reason="parameter_missing")`；missing_ok 只放行這種缺值。
明確 null 回 None，來源故障與格式錯誤仍拋出。
`session.device_unit(name)` 讀裝置快取的 flux 單位，不讀硬體或更新快取。
它保留 owner 的 A、V、native 或 none 字串。

`tab.read(path)` 使用 dotted string，例如 `"tones.2.drive"`，回 detached `FormField`。
Structured value 保留 owner 的 `YamlValue` mapping，需要 model 時由作者 TypeAdapter 解碼。
Value_status 區分 available、missing、unavailable；available null 是有效觀察，不證明整份 cfg 有效。

寫入路徑是非空 dotted string，例如 `"tones.2.sweep.start"`。
十進位段是完整 list 的原始位置，不按名稱或 participants 順序重編。
空段、負索引與 tuple 寫入路徑會被拒絕。
`tab.set(path, value)` 原樣替換欄位，不選來源或執行 converter。
`tab.select(path, option)` 選 owner 的精確 option label 或 captured module key。
`"Inline"` 或 `"Inline: const"` 等選項沿 owner 的同名同型繼承政策切換。
`tab.command(path, "to_inline")` 複製固定來源並保留 child keys。Owner 在入口判斷 selector，已 inline 時成功、不改草稿，也不發通知。這不依賴 Inline 選項宣告 command；GUI 只在 ref 選項列出 Convert to inline。
未知、歧義、readonly、來源與 ref 祖先錯誤立即拋出，MCP 不重建 Form 內部資料。

set／select 收到 KEEP 就跳過 mutation。None 原樣交 Form，表示清空／關閉 nullable 欄位。
非 nullable selector 收 None 會被 owner 拒絕。
每次操作可保留結構合法但尚未完整的草稿。
`tab.check_ready()` 唯讀驗證完整 Form 與 lowered cfg，不 Run、不捕捉新來源。
無效時拋 `RecipeNeedsParameters`，保留全部 owner path 與 reason。
先前編輯不回滾，Run admission 仍會再次驗證。

可用 [Lab recipes 入口](../../../../zcu_lab/recipes/README.md)查 recipe 用途和作者契約。操作哪個 adapter 就以該 adapter 名呼叫 `recipe_guide`。

## 自訂步驟

主體先設實驗值，套完 overrides 再檢查整份 Form：

```python
from zcu_tools.mcp.measure.recipe_api import (
    KEEP, Keep, Overrides, RecipeInputs, RecipeReport, RecipeSession,
    ReuseTabId, SingleTarget, recipe,
)


class PulseInputs(RecipeInputs):
    target: SingleTarget
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    gain: float | None | Keep = KEEP


@recipe("synthetic_pulse", "Set a pulse gain and acquire the current form")
async def synthetic_pulse(session: RecipeSession, inputs: PulseInputs) -> RecipeReport:
    tab = session.open_tab(
        "synthetic", target={"qubit": inputs.target}, reuse=inputs.reuse_tab_id,
    )
    if not isinstance(inputs.gain, Keep):
        tab.command("pulse", "to_inline")
    tab.set("pulse.gain", inputs.gain)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()
    await tab.run()
    with tab.save_on_exit():
        return RecipeReport()
```

來源選擇、編輯、驗證與 Run 都由主體明寫。分析、問答、寫回與保存仍是各自獨立的操作。
明填 scalar 前直接 command to_inline，再 set。已 inline 時 command 不改值。
單 kind module 與巢狀 waveform 同規則，不以選 Inline 或固定 const 改掉原 family。
全部 scalar 省略時不切來源，來源故障不 fallback。
Center／span 必須成對提供或省略，缺一個就回 needs_parameters 指名另一欄。
不從現有 endpoints 或校準推算，null 原樣交 owner、不參與算術。

## 分析與互動

作者用 `await tab.run()`、`await tab.analyze("primary"|"post", result=T)`、
`await tab.ask_writeback()` 串接流程。
Run 回 `RunResult`，不自動保存。
Analyze 用 TypeAdapter 將 owner summary 驗證為 T，不補欄位或修資料，也不自動保存或 preview。
`interactive=True` 明確開啟互動交接，公開 `PendingAnalysis(tab, stage, op)`。
Status／wait 提前回 `status="interactive"`，GUI 完成同一 operation 後原 await 繼續，不建第二個 runner。

`RecipeTab.analyze(stage, result=T, updates=...)` 接受 `Mapping[str, YamlValue | Keep]`。
Recipe 直接傳 dict，例如 `updates={"dual_exp": inputs.dual_exp, "skip": inputs.skip}`。
Key 是 adapter 的具名分析參數，value 使用該欄位的原生單位，不求值 Form Expr 或換算單位。
RecipeTab 送 owner 前略過 KEEP 項，明填 null 原樣傳給 owner。
省略、空 mapping 或全 KEEP 都保留 owner 參數。
Owner 在同一個 tracked Primary／Post operation 驗證並套用更新，不先開另一個分析 operation。
`interactive=True` 仍交付 PendingAnalysis，由 `tab_interact` 的 done 完成原 operation，恢復原 recipe await。
`answer_and_wait` 將回答交給明確提出問題的 recipe，由 recipe 決定後續動作。
未知參數、型別不符與 owner admission 錯誤直接回報，不重試。

## 寫回決定

`ask_writeback(stage="primary")` 或 `ask_writeback(stage="post")` 只詢問指定階段目前的候選。
省略 stage 或傳 `None` 會詢問所有已分析階段的候選。
指定階段尚未完成分析時，helper 在讀取候選前向 recipe 作者拋出 `WritebackStageNotAnalyzedError`。
Recipe 可按任意順序多次呼叫 `ask_writeback`。空候選直接返回略過決定。
單 qubit 與 mux GE recipes 都在 Primary 分析後先詢問並處理該階段的寫回，再分析 Post 並詢問 Post 的寫回。

回答格式、拒絕原因和圖片交付見[寫回題與審查圖](execution.md#寫回題與審查圖)。

`tab.accept_writeback(decision.selections)` 把選取與覆寫交給 GUI owner，使用當下 draft 的值與目的地。
每次詢問都替換該 tab 的 proposal。作者只可接受最新 proposal 的候選。
不在最新 proposal 或重複的 ID 會在第一筆寫入前拋出 `InvalidWritebackSelectionError`。
要接受已不在最新 proposal 的候選，先重新詢問其 stage。
`tab.writeback_accept` 的 ID 與覆寫欄位、當前草稿預檢及各 pane 寫入順序見 [Measure RPC〈Captured writeback〉](../../gui/app/measure/remote/README.md#captured-writeback)與 [ADR-0075〈Captured writeback acceptance〉](../../../../docs/adr/0075-agent-interface-layers.md#captured-writeback-acceptance)。MCP 如何回報部分成功、逾時與重查方法，見[分析、互動與寫回](operations.md#分析互動與寫回)。
`WritebackReceipt.items` 是 owner 確認成功 ID 對應的原捕捉候選，不是寫入值快照。
實際寫入值與目的地取 owner 當下 draft。Receipt 以 pane 與 owner item ID 關聯 confirmed items，不拿 alias 名稱比 concrete target。
Proposal、receipt 與 full details 的 structured mappings 各自分離，不共用 retained acceptance evidence。
以 selection 的 `value` 或 `edits` 指定覆寫。Proposal 的巢狀值與 owner 草稿各自獨立。
作者可檢查收據或呼叫 `receipt.raise_for_error()`，不可將 decision.accepted 當作寫入成功。
Full details 的 writeback_receipts 保留每次接受的確認項目與錯誤。寫回失敗離開 `save_on_exit()` 區塊時仍會保存。
`WritebackDestination.path` 是 owner 原樣的 opaque actual_path，
entry_name 與 point 是 preview 當下作用中的位置，不是固定來源或寫入授權。
Global 的 point 為 null，未開 entry 時兩欄皆為 null。Apply 重新取得作用中的文件組。

## 保存 Run

`tab.save()` 只同步呼叫一次 `tab.save_artifacts(artifacts="all")`，
對象是 raw data、Labber 與已完成階段的 JSON／圖。哪些會寫、全部已存時回什麼，見 [Measure artifacts〈保存狀態〉](../../gui/app/measure/artifacts/README.md#保存狀態)。
RPC 在 GUI owner 同步完成，沒有 Save operation 或 handle 要 await。
個別輸出失敗沿 owner report 回報，不阻止其他輸出。
Transport 失敗會傳遞錯誤，不宣稱任何未收到的 raw 收據。
寫回題的暫存圖由 `question.evidence.figures` 回報絕對路徑。

取得 Run 結果後，用 `with tab.save_on_exit():` 包住分析、寫回與回傳報告的程式碼。
區塊在進入時固定這次 Run，離開時同步嘗試保存一次。GUI 以 `result_superseded` 拒絕已被新結果取代的來源。
若 tab 尚無已受理的 Run，進入區塊會拋出 `RuntimeError`。
需要立即保存及檢查收據時，可另外呼叫 `tab.save()`。

核對逐檔成功與收尾錯誤時，讀[保存收據](execution.md#保存收據)。

## 取消與錯誤

根 recipe／workflow 取消在下一個 await 丟共用 ScriptCancelled，普通 Exception 子類，
不是 asyncio.CancelledError。進行中的 Run 先合作 drain、保留 run_id／stop_requested，再讓 await raise。
Recipe 在 `await tab.run()` 返回後進入 `save_on_exit()`，離開區塊時由同一 worker 同步保存固定的 Run。

取消後的資料、終態與缺參路徑見[取消與缺參](execution.md#取消與缺參)。

GUI Run／Analyze 的終局失敗在 recipe 中是帶原診斷的 `GuiRpcError(reason="operation_failed")`，不重建 GUI 的例外型別，也不把 stop token 當成錯誤通道。

Analyze 回傳就發布結果。Analyze、record 或 writeback 拋錯時，recipe 向作者 raise，
保留 operation 的原始錯誤訊息，不辨識例外型別。
作者可自行接住錯誤，選擇保存、跳過、重試或停止。
成功 result 按作者提供的 T 驗證，缺欄位與型別不合仍 raise。

## 報告

`RecipeReport` 提供 writeback_applied、analysis_failure、fit_quality 與 diagnostics。
作者填入 owner 的事實，基底不決定 fit 是否可接受，也不自動寫回。
`recipe_api.FitQuality` 與 `QualityIssue` 直接匯出 analysis owner 的同一型別。
取捨見 [2026-11-20〈Recipe 報告與執行進度〉](../../../../docs/discussions/2026-11-20-recipe-report-polish.md)，也可從[討論紀錄索引的 agent 介面](../../../../docs/discussions/INDEX.md#agent-介面)查到。
`await tab.analyze("primary", result=OwnerSummary)` 回傳的 result 使用 owner 型別，recipe 不另宣告鏡像。
`report_number(value)` 保留有限數的原始精度，None、NaN 與 infinity 轉為 None，不換單位或四捨五入。
