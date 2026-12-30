# Measure GUI contracts

**讀者：** lab-author、framework-dev、agent。查閱 concrete adapter 的來源、分析、writeback 與 capability 契約。

使用者入口見 [tutorial](../tutorial/README.md)。

## 目錄

- [Ownership](#ownership)
- [共用 lifecycle hooks](#共用-lifecycle-hooks)
- [Mux OneTone](mux/README.md#mux-onetone)
- [OneTone、TwoTone 與 Lookback](#onetonetwotone-與-lookback)
- [Reset adapters](twotone/README.md#reset-adapters)
- [Singleshot 與 Readout optimize](#singleshot-與-readout-optimize)
- [JPA adapters](jpa/README.md#jpa-adapters)
- [分析輸出與 Form cfg](#分析輸出與-form-cfg)
- [Capability 宣告與實作](#capability-宣告與實作)
- [修改原則](#修改原則)

core.py 的 Experiment 擁有 run 與 analyze 的計算；gui.py 只接線、解析來源、決定 writeback 與 operator guide。
擬合、逐 tone 迴圈、失敗隔離與結果型別屬於 core。GUI 為 writeback 做的有限值檢查與摘要整理不算分析計算。
逐 tone 的分工見 [Mux OneTone](mux/README.md#mux-onetone)。
修改實驗前讀 core.py、form.py 與 gui.py，分工規則見 ADR-0072。

`gui.py` 以具名參數組裝 Adapter。框架在 Open／Reset 呼叫 adapter 的 `make_form(ctx)`，表單定義留在 `form.py`。
PostAnalysis 的 writeback 與 primary 各自持有 opaque draft，adapter 不接觸 Writeback 實作。
`RecordWriteback` 只 append adapter 提供的 JSON object，framework 不補座標。
格式由 adapter 間的 policy 決定，見 [Record policy](measure-authoring.md#record-policy)。
Adapter 寫 record 時從 Run 複製完整 device snapshot；mux 的 global coil 與各 local 線都保留。
缺 metadata 或 snapshot 時，adapter 記 `no device snapshot` warning 並省略 record，其他 proposals 不受影響。
RPC kind 與 ID prefix 使用 `record`，written key 使用 `records`，不接受舊名稱。

## Ownership

實驗 Form 不提供首發等待。不要在輸入型別、隱藏欄位、Open／Defaults 初值或來源資訊保留 `initial_delay`。首發等待由[取數程式與 builder](experiment-authoring.md#builder-與-module-的生命週期)決定，不是操作員可調的 `relax_delay`。

T1、T2Echo、T2Ramsey、AmpRabi、LenRabi 與 GE 的 summary 包含 core-owned fit_quality。共用 mechanics 只投影數值與具體 summary 路徑，不重算品質。GUI 與 MCP 讀同一份結果，低 r2 不增加 accept 門檻。GE 保留 joint／ground／excited 身分，post 不產生新 fit。

- `zcu_tools.gui.app.measure.adapter.value.Adapter` 擁有共用的 framework implementation，不含實驗 policy，也不認得 Experiment。作者傳入 spec，experiment_tag 由 spec.tag 取得。此 package 提供實驗定義與 domain support。
- `lookback/`、`onetone/`、`mux/`、`twotone/`、`singleshot/`、`jpa/` 擁有 concrete experiment definitions。Leaf 的 `gui.py` 對應 `core.py`。專用 helper 留在 leaf；同群組共用的 helper 留在 family。
  [JPA adapters](jpa/README.md#jpa-adapters)列出校準順序與取數初值。
- `support/measure/` 是公開支援 package，提供至少被兩個 concrete adapters 共用的 mechanics。
  已定案且供多個 Form 共用的初值政策也可集中在具名 domain helper，例如 T1 時間尺度、Rabi 候選與讀出掃描的長度差。
  Tone 掃描的 Stop 來源見 [Singleshot](singleshot/README.md#tone-t1-初值)，多 qubit 的等待見 [Mux](mux/README.md#mux-readout-與表單初值)。
  各 Form 仍明確選擇倍率或場景，並組合表單結構。校準政策不進入 generic framework，也不擴及 writeback 或實驗順序。
  本 package 不擁有 registry order，也不 import concrete adapter。
- `support/resonator.py` 不依賴 GUI，供 `onetone/freq` 的 One pole 與 `mux/onetone` 共用模型擬合。各 core 選擇 renderer 和擬合選項，各 adapter 解析 delay prior 並決定寫回。單 resonator 的路徑見 [One-tone 分析與寫回](onetone/README.md#freq-的分析與寫回)。Core 不經 `support/measure/` 載入 GUI。
- `../definitions.py` 明確列出可重載的 adapter catalog；`../components/` 擁有 startup-only component schema 註冊。
- Reload experiments 會重建 concrete adapters 及 family helpers，但保留 framework `Adapter` 與 `support/measure/`。
  修改這些共用基礎層需重啟 app；concrete module import 不得有硬體或背景工作副作用。

儀器名稱欄位使用 `from zcu_tools.cfg_model import DeviceName`，例如 `flux_dev: DeviceName` 或 `dc_device: DeviceName | None`。`FieldMeta` 仍提供 label 與 description。Form adapter 自動列出 Open／Reset 時捕捉的儀器名稱，不使用 choices 驗證 membership，清單外字串仍可提交。預設顯示下拉，欄位右鍵的 Edit as text／Choose from list 執行欄位的 `toggle_text` command，agent 用 `draft_edit(target={"kind":"tab","tab_id":"t3"}, ops=[{"path":["flux_dev"],"command":"toggle_text"}])`。切換保留目前值，模式不寫 cfg 或保存。Reset 及重建 FormState 的 Refresh sources 回預設下拉。手寫 workflow FormModel 改從 `zcu_tools.gui.form_adapter` import `DeviceName`，由 alias 附加同一 provider。Component 名稱與 library key 不使用此標記。Provider 的欄位與建議值規則見 [Form adapter〈選擇入口〉](../../lib/zcu_tools/gui/form_adapter/README.md#選擇入口)。

## 共用 lifecycle hooks

作者宣告五種 frozen、keyword-only 值。完整簽名見
[Adapter 與 stage values](../../lib/zcu_tools/gui/app/measure/adapter/value.py) 和
[typed hooks](../../lib/zcu_tools/gui/app/measure/adapter/hooks.py)。

| 宣告 | 來源與結果契約 |
| --- | --- |
| `Adapter(spec, make_form, run, guide, analysis=None, post_analysis=None)` | 接上保存 spec、表單、Run 與 guide，不宣告 capability 或 artifact hooks。 |
| `Guide(markdown, schematic=None)` | 指名 operator guide 的 Markdown 與選填的 Guide 頁右側示意圖；之後的說明類宣告加在這裡，不加 Adapter 參數。寫法見 [Operator guide 格式](measure-authoring.md#operator-guide-格式)。 |
| `make_form(ctx)` | 回傳 Form[T_Input]，型別可不同於實驗 cfg。Open／Reset 用固定來源建 fresh input；Refresh 保留輸入與已解析初值。 |
| `run(inp, *, context)` | 接收 Form 輸出，自行轉成實驗 cfg、呼叫 core 並回傳 RunRecord。沒有轉換也宣告本地 run。Host 保留 record 與實際 cfg，不另外包 record。額外驗證在 run 開頭進行。 |
| `Analysis(fn, options=None, writeback=None, summary_lines=None)` | 接 typed request。options(source, env) 生成初值物件；其型別提供欄位，用 `FieldMeta` 宣告名稱、單位與說明，寫法見[表單文字](figure-style.md#表單文字)。 |
| `PostAnalysis(fn, options=None, writeback=None)` | 接已採用 primary 結果；options 另收該結果，writeback 使用獨立 draft。 |
| `restore`、`data_item`、`analysis_item` | Framework 依 spec 提供，作者不覆寫。不做 I/O、不讀目前表單或重捕歷史。 |

RunRecord 明確配對實驗 cfg 與 Result，framework 不從 opaque handle 猜 cfg 或資料。
Primary options 在成功 Run／Load 後建立表單時生成一次，post 在 primary 成功後生成一次。
Schema 查詢、JSON 重建與分析點擊不重跑生成函式。使用者編輯後的物件交給 fn。
無 options 時表單為空但分析仍可用。
Options 拋錯時結果照留，該階段停用並顯示錯誤訊息，直到下次重新生成，
見 [Tab admission](../../lib/zcu_tools/gui/app/measure/README.md#tab-admission)。
要核對已發布的 Primary 結果使用哪些 options，見 [Completion and provenance](../../lib/zcu_tools/gui/app/measure/remote/README.md#completion-and-provenance) 的
`result_params`、`source_operation_id` 與帶 `operation_id` 的 `tab.get_analyze_result`。
Primary 發布時呼叫 `summary_lines(source)`。回傳有序的純文字 tuple；缺少來源值就省略該行。
GUI Analysis 依原順序顯示 adapter 摘要行。MCP 透過 RPC 的
[AnalysisPresentation](../../lib/zcu_tools/gui/app/measure/remote/README.md#analysis-presentation)
回傳同一份摘要行與來源 Run ID。Save 不將摘要行放入原生分析 JSON。採集設定的範圍見[呈現指南](figure-style.md#r10圖放理論重點採集設定放摘要)。
Save／MCP 將 native 分析結果交給 [Measure 的共用摘要轉換](../../lib/zcu_tools/gui/app/measure/README.md#immutable-definition-values)，不呼叫實驗 serializer，也不要求結果 base。
結果根須為 dataclass、pydantic model 或字串 key 的 Mapping，summary 固定為 strict JSON object。
Converter 依原生欄位名轉換，非有限數值轉為 null。Live RPC 的 `invalid` 回報對應路徑，
保存文件只含 pane、parameters、summary，不保存 invalid；重開存檔只看得到 null。

[`LoadService`](../../lib/zcu_tools/gui/app/measure/services/load.py) 保留目前表單與其固定來源，
不從 loaded record.cfg 回填。分析與寫回求值用檔內 `ParameterSnapshot`；缺快照用空內容，不讀取歷史 point 的現存值或目前 aliases。見 [ADR-0063〈歷史 Load 與 cfg 版本〉](../../docs/adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)。
保存路徑、格式與檔案寫入由 framework 的
[`ArtifactHandover`](../../lib/zcu_tools/gui/app/measure/artifacts/handover.py) caller 與
[experiment artifacts owner](../../lib/zcu_tools/experiment/README.md#實驗介面與資料) 負責。


## OneTone、TwoTone 與 Lookback

[One-tone adapters](onetone/README.md#one-tone-adapters)說明 readout slot、SNR 停止條件與 FluxDep。
[Lookback](lookback/README.md#表單與寫回)與 [Twotone](twotone/README.md#頻譜與時間掃描)各自定義 FIT 摘要與圖。其餘 adapters 同樣使用 explicit records，framework 不提供 pyplot 或舊簽名 fallback。

## Singleshot 與 Readout optimize

[Singleshot adapters](singleshot/README.md#singleshot-adapters)從量測來源讀分類校準。
[Twotone 讀出最佳化](twotone/README.md#讀出最佳化)說明補量、分析和寫回。

## 分析輸出與 Form cfg

Form 以固定 FormEnv 求值、轉換並驗證 T_Input。Guard 接受隔離副本後交給 adapter.run；
框架不猜實驗 cfg 的形狀，也不提供 extras／lower 或 validate_run_request。
RunContext 擁有 devices、SoC handles、plots 與 cancel_signal。Run owner 在取得 hardware lease 後、
呼叫 adapter.run 前捕捉 device snapshot，供當次 acquisition evidence 使用。
分析與 writeback 只讀 record 與各自固定來源，不讀目前 Form input。

實驗自行定義 typed 成功輸出的欄位，決定需要保留的選項與重現資訊。
Framework 保存來源、分析輸出與圖，不要求完整 options 或保證可重現性。
`params` 保持表單輸入，不以分析輸出替換它。
GUI 與 remote 讀同一份已提交輸出；取消或失敗不覆蓋前次成功紀錄。

`form.py` 以 `Form(input_type, tree, ...)` 集中表單結構、初值與來源選擇。
輸入型別的 annotations 與 FieldMeta 定義型別、驗證和欄位顯示資訊。
需要轉接時宣告具名 Input，由 adapter.run 轉成實驗 cfg；record 只保存實驗 cfg。
Generic model 生成、module materialization 與 typed cfg 轉換由
[`zcu_tools.gui.form_adapter`](../../lib/zcu_tools/gui/form_adapter/README.md) 擁有，
通用輸入狀態與驗證由 [`gui.form`](../../lib/zcu_tools/gui/form/README.md) 擁有。
Concrete Form 選擇 `support/measure/` 的 domain helpers；實驗結構與初值政策仍由 lab 擁有，
不移入 generic framework。

## Capability 宣告與實作

Capabilities 由 Adapter 的 primary 值型別與 post_analysis 有無推導，不由作者手填。
所有 Run 都需要 SoC。所有 adapter 都可按 Load，包括 mux_flux 四個實驗；
spec 判定檔案是否相容，不支援時顯示原因並保留舊成果。
2.0 cfg 不轉換，Load 後 record.cfg 為 None，資料、metadata 與 cfg_issue 保留。

Adapter 有七個型別槽，配對實驗 cfg、raw Result、primary options／result、post options／result 與 T_Input。
T_Input 預設為實驗 cfg，四個可選分析槽預設 None，由具名參數推導，不手寫泛型。
建值時驗必要輸入，不做 I/O；registry 只接受 Adapter、檢查名稱非空與不重複。
異質 registry 的型別抹除集中於註冊處，不加入 class/value 相容路徑。
Figures-only 分析回 None，具名圖與空數值摘要照常保留，不提出 writeback。
即使沒有數值結果，已發布的圖也可讓 `has_analyze_result` 成立。
RPC 的空摘要見 [Analysis presentation](../../lib/zcu_tools/gui/app/measure/remote/README.md#analysis-presentation)；recipe 如何接收空結果，見 [作者可呼叫的操作](../recipes/README.md#作者可呼叫的操作)。
`onetone/power_dep`、`twotone/power_dep`、`twotone/zigzag` 與 `jpa/flux_onetone` 從明確的 Run／Load 來源提供 figures-only Analyze。Load 不自動畫圖。按 Analyze 發布具名圖與有來源 cfg 時的 Reps × Rounds，不回傳數值 Analysis 或 writeback。

## 修改原則

1. 單一實驗的初值政策留在其 `form.py`；其他設定、文字與流程 policy 留在 authoritative adapter file。
2. helper 確實出現第二個 caller，且有清楚 mechanics seam 或符合上述共用初值政策邊界時，才移入 `support/measure/`。
3. 不以 forwarding wrapper 隱藏單行邏輯；不讓 `support` 解讀 registry key 或實驗順序。
4. 新增 adapter 時同步加入 `../definitions.py` 與 operator guide；測試邊界與驗收方式遵循 [ADR-0072](../../docs/adr/0072-module-boundaries.md#分層)。改到 Analyze 或 PostAnalyze 接線時，另做 [Analyze GUI 接線的核對](../../tests/gui-validation.md#analyze-gui-接線的核對)。

單一實驗的 range centre/span/fallback 直接寫在其 `form.py`。已定案且多個 Form 共用的初值來源、有效性與首次值，可由上述具名 domain helper 擁有。
writeback target/description/role 仍直接寫在 authoritative adapter；共用 writeback helper 只提供不含這些具體值的 parameterized mechanics。
