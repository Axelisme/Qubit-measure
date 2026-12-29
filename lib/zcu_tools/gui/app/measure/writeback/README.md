**讀者：** framework-dev。維護 Measure 的寫回提案、審查視窗、Apply 和提交收據。

# `gui.app.measure.writeback`

Adapter 交 [`items.py`](items.py) 的 parameter、module、record 或 arb 資產提案。[`WritebackService`](service.py) 建立 draft，注入 context 的寫入能力；`WritebackDraft` 持有來源、Form、目前內容及 applied state。[`contracts.py`](contracts.py) 定義 edit、preview 及提交型別。[`WritebackControlFacet`](control.py) 負責 tab／pane 放行和 detached receipt，Qt 與 RPC 走這個入口。命令與保存的權責見 [ADR-0008〈Writeback proposal 與提交〉](../../../../../../docs/adr/0008-cfg-editor-session.md#writeback-proposal-與提交)。

查目的地與分組順序，讀 [Apply](#apply)。核對預檢與已確認的寫入，讀 [Captured acceptance](#captured-acceptance)。需要追查一次提交的結果，讀 [Submission receipts](#submission-receipts)。

舊 Run 擷取的 library 若是別的主版本，任何一筆提案要讀它時，draft 不含提案，`unavailable_reasons` 寫明原因；分析結果照常發布。其他錯誤仍讓分析失敗。

## Complete module proposals

[`calibrated_module_writeback`](proposal.py) 從 Run／Load 的只讀 capture 建立完整 `ModuleWriteback`。用當次受測 cfg 核對 capture 所指的 module，排除 metadata 和本次精確更新的欄位；例如更新 `tones.1.classifier` 仍核對該 tone 的頻率和 ADC。等值 inline 副本可匹配，也可匹配以不同 child key 表示的等值 cfg；提案保留 capture 的原 child key。

`metadata.<key>` 更新單個 literal key，保留同份 capture 的其他 key；值須是有限 JSON。其餘更新透過 model field path，完成後驗整份 Spec。Builder 不讀 live library。Apply 用完整提案替換，所以被替換的舊 metadata 不會自動合併，後 Apply 的完整提案也可移除前一筆寫入的欄位。**Changes from library** 比對目前與提案的葉，含 metadata 新增和移除；布林與數字分開，含點的 key 用如 `metadata["fit.ci"]` 的表示。

## Dialog lifetime

Ledger 經 `detach()` 結束 `LifetimeScope` 和尚開的 editor。`ExpTabWidget` 為兩個分析 pane 都登記清理。Dialog 完成前移除 callback 與 Form 訂閱，不等 Qt 子元件刪除。Module Edit 編輯獨立的表單輸入與 metadata，[與 Inspect 共用的 Metadata editor](../../../session/README.md#inspect-的編輯與範本)按 OK 後只改副本的預覽。Cancel、Esc、關窗或 owner 退役捨棄副本，不改 shared draft 或 Apply-as。

Save 驗證後透過 control 先將 Form 和 metadata 裝回 draft，再提交變更的 Apply-as 名稱，不寫 library。若 Apply-as 改名被拒，已安裝的 Form 和 metadata 仍留在 shared draft，不回滾。拒絕時留窗就地顯示錯誤供修正，無效本機輸入不能 Save。允許開啟無效 shared draft 來修，Writes to library 和 Changes from library 仍顯示 unavailable，直到有效副本 Save 回 shared draft。Ledger 在 dialog 完成後更新。要寫入按 Apply Selected。

## Initial selection and notes

Adapter 可省略候選，或保留而設 `selected=False`。預設選取，`note` 預設 None。Draft 保留兩者，GUI 在目的地下顯示 note，RPC preview 回同一段文字。編輯、改目的地或 Apply 不重新評估品質；人工選取不表示通過品質判準。

## Record 列

`RecordWriteback` 帶 adapter 組裝的 JSON object；框架不補座標、不查裝置或 alias，也不因缺裝置資訊而省略提案。Producer 格式見 [lab Record policy](../../../../../../zcu_lab/v2/measure-authoring.md#record-policy)，元件樣本的路徑與信封見 [Entry〈樣本歷史〉](../../../../resources/entry/README.md#樣本歷史)；accepted 是另一種 [Records ledger 事件](../../../../resources/entry/README.md#records-ledger)。Wire 名稱見 [Captured writeback](../remote/README.md#captured-writeback)。

GUI 的 Writeback Ledger 目標欄為 `<元件名> · record`，未 Apply 有 `*`，Current 為 `entry record`。Proposed 以單行逗號分隔的 `key=value` 顯示純量，巢狀欄位只列名稱與項目數，不辨識裝置或單位。過長從中間省略，tooltip 與 Copy 提供完整 JSON。Record 不開 Edit。

## Arb 資產列

`ArbAssetWriteback` 提議將已驗證 I/Q 樣本保存至 entry 資產庫，`target_name` 是資產 key。Ledger 目標欄顯示 `<key> · arb asset`，可選取但不能改樣本或目標。Current 分 `absent`、`identical` 和 `different`；同 key 不同樣本會提示 Apply 將失敗。Proposed 與 Copy 顯示同一份樣本摘要；摘要的鍵和 warning 的 wire 投影見 [Captured writeback](../remote/README.md#captured-writeback)。

Module Form 建立時固定 arb 選項，包含既有資產、同 draft 資產提案及該 module 已填的 key。取消勾選資產列不拔掉選項。Module 中的引用照字串保存，解析波形時才驗引用；寫資產的 key 語法在追加 accepted 事件前即驗。

## Apply

來源 capture 供提案取值與解 alias／slot，不決定目的地。Preview 和 Apply 都查當下作用中的文件組；Preview 不鎖住 Apply 位置。未開 entry 仍可預覽且 current 為 null。UI／RPC 的寫入入口先走 [WRITEBACK admission](../README.md#tab-admission)，即使送空選取也先驗 entry，未開 entry 回 `no_context`。直接呼叫 draft 的 Apply 不走這份 guard；選取為空時是 no-op，有項目才要求寫入位置，缺位置也回 `no_context`。缺來源文件不自動阻擋 concrete parameter 或 record；Record 仍須可用的 `run_id`，提交到 global 時樣本 point 為 null。

`ParameterWriteback.create_kind` 預設 None，元件不存在就失敗。明給 registered kind 可新增元件，未提議欄位用 model defaults；已存在時只改提案欄位，不改 kind。建立與修改同屬 parameter 單檔 edit。

Primary 和 Post 同時選取時按此順序提交。兩者是分開的 accepted 記錄與各自的 edits，不是合成一筆交易。[Entry〈apply_writeback〉](../../../../resources/entry/README.md#apply_writeback)列 accepted 事件、資產／參數／library／record 各組的提交順序，以及失敗保留哪些已寫入的部分。GUI 只標記確認成功的列。Apply 同步執行，不自動重試。

`gate/cz` 提案必須包含兩支 inline PulseSpec；若改給 library key，拒絕並指出欄位。Library 保存完整 Spec，不保存 provenance 或逐葉 stderr。[Context〈Module library〉](../../../../resources/context/README.md#module-library) 說明 inline 要求、單檔驗證和未變 bytes 的快取；快取舊文件不替代新 draft 的驗證。

## Captured device evidence

[`WritebackService.create_draft`](service.py) 接受固定裝置設定或 detached Run 證據的 reader。建立 draft 不呼叫 reader；讀 `draft.device_snapshot` 才取得隔離設定。歷史格式由 experiment owner 在該次讀取驗證；欄位錯誤保留其路徑，不換成 None 或空 mapping。Post 延續 Primary 的 reader，建立不需裝置的 Analyze／Post 不預驗這份證據。

## Captured acceptance

[`WritebackService.accept_drafts`](service.py) 在同一次 owner 呼叫先檢查所有 owner、draft 存活和選取 IDs，再安裝 edits 並驗所有選定草稿的最終內容。Unknown 或 duplicate ID 在寫入前拒絕；目的地還未寫時的預檢拒絕不回滾已安裝的 draft 編輯。Edits 停在第一筆被拒的操作，之前的項目與操作留在草稿。普通無效值也可留在草稿。預檢驗的是選定提案，不保證稍後每個目的地都可寫，也不驗 module 的 arb 引用。ID 只在當前 draft 內有意義，例如 Primary 換稿後若重用 `ml-1`，原題的 `ml-1` 指到新稿那一列。問答期間 draft 編輯或替換的裁定見 [ADR-0075〈Captured writeback acceptance〉](../../../../../../docs/adr/0075-agent-interface-layers.md#captured-writeback-acceptance)。

實際寫入 owner 在單組成功時交逐項 actual values。GUI 依 committed index 對回 item、pane 和固定目的地，不以 path 或 applied 數猜，也不在整批最後 readback。失敗可回已確認前綴及診斷。單一 draft 的 `WritebackDraftApplication.applied_ids`、`values` 已確認，`.written` 卻是準備路徑，不等於已提交。跨 pane 的 `WritebackAcceptance.written` 則保存各 pane 的確認值。RPC 的 `written` 是另一次投影，見 [Captured writeback](../remote/README.md#captured-writeback)。

## Submission receipts

用已存在的 tab 呼叫 `begin_writeback(tab_id)` 保留一次性 `submission_id`，不驗 draft、不寫入，也不授權。帶 ID 給 `write_writeback_for_pane` 或 `accept_writeback`，仍在 owner thread 同步執行。未知、其他 tab 或已用的 ID 會拒絕。

`get_writeback_receipt` 回 detached 的 pending／completed／failed 與成功前綴。Pending 可能是只 reserve，也可能還在執行。成功列保存 pane、item、實際值及當次位置；不因後續編輯或換位置而變。[`WritebackSubmissions`](submissions.py) 把收據保留到 GUI owner 銷毀，關 tab 不會清除。逾時不取消同步寫入。查詢方式見 [Measure RPC〈Captured writeback〉](../remote/README.md#captured-writeback)。
