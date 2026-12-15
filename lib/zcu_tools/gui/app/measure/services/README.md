# Measure services

**讀者：** framework-dev、agent。查找 Measure application 操作的 owner，以及 service 與 session、UI、remote 的接縫。

## 操作 owners

`app_services.py` 建立 `AppServices`，將同一組 owners 交給 Controller。
UI 與 remote 經 Controller／control facets 呼叫這些 owners，不各自建立量測流程。
命令在同一個 owner turn 做 admission 檢查再以 tab ID 交給 service；Run 交的是已固定、含 tab ID 的 `RunInputs`。

| 模組 | 負責的操作 |
| --- | --- |
| `tab.py`、`tab_form.py`、`tab_input.py` | 建立與關閉實驗 tab，捕捉表單來源並管理輸入。 |
| `guard.py` | 統一 tab action 的 domain 前提與 tab busy 判斷，回傳 admission decision。 |
| `run.py`、`analyze.py`、`post_analyze.py` | 執行 Run、primary analysis 與 post-analysis。 |
| [`pane_commit.py`](pane_commit.py) | 規劃 artifacts、提交 pane、遞增版本並清理退役資源。 |
| `load.py` | 將已保存的成果交回 app 的 tab／pane 流程。 |
| `workflow_control.py`、`workflow_run.py`、`workflow_tab.py` | 將 workflow 註冊、執行與 tab 交接接到同一份 session。 |
| `startup.py`、`experiment_reload.py`、`workspace.py` | 執行啟動、重載與目前程序內的 workspace 重建。 |
| `results_index.py`、`results_comparison.py` | 唯讀索引保存成果，將已存 summary 投影為比較列，不重新分析。 |
| `results_index_owner.py` | 為瀏覽器啟動一次背景索引，在 owner thread 交付每個 entry。 |

## Results index

[`scan_results`](results_index.py) 可依呼叫端明填的單段 entry 名稱選擇掃描範圍。`ResultsIndex` 只讀 Database run 的原生檔。身分、角色與開始時間取自 `data.h5` metadata；沒有可讀的 metadata 就留空，不查 ledger 或用目錄名猜。只存圖或 analysis 的 run 照常列出成果。
`datafile.read_docs` 在同次開檔取 metadata 與 cfg；一份壞掉不遮住另一份。Run 檔案的讀取錯誤留在 `ResultRun.issues`，不影響其他成果。無法安全列舉的 Database 項目以 `ResultsIndex.issues` 回報 entry、路徑與原因，不偽造 run。進度計入空目錄和有診斷的 entry，不計入 Database 下的普通檔案或不存在的指定名稱。

`ResultsIndexOwner` 借用既有 executor 與 owner scheduler。索引不取得 handle 或 hardware lease。Controller 關閉時發出合作取消，再等背景工作與交付結束。掃描在每筆 run 之間檢查取消，不中斷已開始的檔案 I/O。

`ResultsIndex` 固定掃描時解析的 `Database`。文件和圖檔讀取、縮圖 stat、Open 的 native path 都重驗設定根與 run 範圍。不跟隨超出範圍的 symlink；根改指或不再是目錄時拒用舊索引，不改綁到新根。`checked_data_path` 只查索引中的精確路徑，不讀檔、不做 Load admission。GUI 如何從選中項目交給 Load，見 [Measure Qt views](../ui/README.md) 的 Results browser 說明；跨模組分工見 [ADR-0092](../../../../../../docs/adr/0092-experiment-figure-presentation.md) 的〈Results browser 唯讀檢視〉。

## Run、Load 與 pane 提交

Load 只使用檔內 experiment tag、資料與參數快照，不讀 live point 或先驗完整 RunMetadata。缺快照使用空參數內容；壞快照由 owner 報錯，Load 保留原 pane 並回傳指名來源檔的 LoadDataError。未用的歷史 metadata 欄位延後到使用或完整投影時驗證。Analyze 與 interactive analysis 固定 detached metadata，將裝置證據 reader 交給 draft。Post 延續 Primary 的 reader，不在啟動時投影裝置設定。真正讀取 draft.device_snapshot 時仍由 experiment owner 驗證並回報欄位路徑。

Run、Analyze、PostAnalyze、Load 與 Tab 將 pane 提交或退役清理交給 `pane_commit`。
Composition root 將同一個 `SaveService.plan_layout` 注入四個結果 producers，預覽與 Save 共用 adapter stem 及 `bind_run_outputs` 的路徑計算。
逐欄讀取的 run_id、experiment 與 device_snapshot 不受其他欄位缺漏影響。
[Artifacts 的預覽與 Save 規劃](../artifacts/README.md#輸出規劃)說明 Load 何時保留舊 pane、何時不排輸出，以及 Save 如何重算路徑。`OutputPlanningError` 回到 Analyze 或 PostAnalyze 時，owner 記 log 並重試不含輸出規劃的提交。這次提交成功才標 `finished`。
`GuardService.admit` 統一 domain admission，啟動時的 hardware exclusion 仍由 operation gate 裁決。
各 operation 決定終局與觸發清理的時機。
State 保存已提交的 tab 與 pane 狀態，只被動交換已備妥的 pane 與 artifacts，回傳退役資源。
State 不規劃 artifacts、不遞增提交版本，也不清理退役資源。
`ports.py` 定義 service 合作時使用的 snapshots 與窄介面，數值分析仍由 adapter 背後的實驗核心負責。
`TabService.get_snapshot` 投影 Run pane 的載入路徑、採集 Run ID 與歷史 Entry／Point，供[實驗 tab tooltip](../ui/README.md#experiment-tab-tooltip)使用。它從已提交的 Run／Load 記錄讀取，不取目前 session 的選擇或 Save receipt。歷史選擇欄位缺失或不可讀時只略過該段；不增加 Load 的拒絕條件。

## Run 證據

`RunService` 在提交 worker 前固定 `DocumentSetCapture` 的參數快照。Worker 以 `RunMetadata` 組內容並將 JSON 放入 `record.metadata`，後續切換 point 不改這份分析環境。
Run 用自己的 `stop_requested` 記錄 GUI Stop 與接受的 selector cancel，不讀 `StopSignal` 的完成或錯誤事實。
Core 回傳後，`RunService` 讀取停止旗標並固定存檔的 `completion`，當時已收到請求才記為 `stopped`。這不判定資料是否完整，也不記錄 [runtime 的 `stop_condition`](../../../../experiment/v2/runtime/README.md#stop-與-retry) 是否命中。之後若仍接受 Stop，只更新 `stop_requested`，不回改 completion。新 Run 或非採集結果替換會重設旗標；[RPC 的結果狀態](../remote/README.md#run-scope-control)投影同一欄位。
[`RunService`](run.py) 在結果發布後才寫 `acquired`。圖表收尾失敗會清空 Data 預覽；路徑規劃失敗會改為發布未規劃輸出的結果。結果發布後，這兩種失敗仍會嘗試寫 `acquired`。沒有保存位置的 storage，或缺少 [`has_native_metadata`](../../../../experiment/metadata.py) 檢查的必填鍵，就略過追加。追加時以 `finished_at` 為事件時間；缺這個時間屬於追加失敗。追加報錯記 log，不補寫。
收尾出錯但資料保留時，Run 仍標 `failed`；GUI、RPC 等待及 recipe 都收到同一句訊息，說明資料已保留、須 Save，並附首個錯誤原因。各項錯誤仍分別記 log。Core 拋錯或無法發布時，不留下這次的新結果，亦不寫這次的 `acquired`。Core 原錯的診斷照常交付，不附上資料已保留的 Save 提示。Failed Run 的 operation ID 與停止請求仍屬當次，不代表有結果。跨 owner 的終局規則見 [ADR-0066〈取消與互動〉](../../../../../../docs/adr/0066-operation-lifecycle.md#取消與互動)。

## 取消

[`OperationControlFacet`](operation_control.py) 直接觸發 live handle 的取消 hook，不逐一查找 service。Live handle 沒有 hook 時拋 `FailedPreconditionError`，原因為 `not_cancellable`。未知或淘汰的 handle 拋 `KeyError`，RPC 回 `unknown_op`。Run 和 device setup 由各自的 owner 合作式停止；沒有取消點的 connect 不會被中斷。
互動 Analyze 由 [`AnalyzeService`](analyze.py) 在 owner thread 取消。若 frontend 有登記 unmount callback，service 先呼叫它卸載編輯器並恢復已提交的呈現，再處置分析 session 與 plots。沒有 callback 就直接處置。卸載失敗只記 log；service 仍清理並交付 `cancelled`。

## 共用資源與相鄰 owners

[session](../../../session/README.md) 擁有 context、SoC、device、progress 與 OperationRunner。
Measure 的實驗與 workflow 使用同一份 SessionServices，借用同一 runner、progress 與硬體 gate。
各操作提供自己的 policy，OperationRunner 執行共用的 operation 生命週期。

保存由 [artifacts](../artifacts/) 擁有，proposal／draft／Apply 由 [writeback](../writeback/README.md) 擁有。
App composition 注入它們，不把保存或寫回權威移到 UI。
共用 owner 與 operation 分界見 [Measure README](../README.md#owners)、
[ADR-0067](../../../../../../docs/adr/0067-gui-application.md) 與
[ADR-0066](../../../../../../docs/adr/0066-operation-lifecycle.md)。
