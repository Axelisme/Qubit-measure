**讀者：** framework-dev。查找 Measure 命令和查詢的實作，以及操作前後哪些事實會發布。

# Measure services

## 操作 owners

[`build_app_services`](app_services.py) 注入 owners 和窄 ports。UI 與 remote 透過 Controller／control facets 送命令；admission 和以 tab ID 轉交命令在同一 owner turn。Run 則交出含 tab ID 的固定 `RunInputs`。

| 入口 | 負責的操作 |
| --- | --- |
| [`TabService`](tab.py)、[`TabFormResource`](tab_form.py) | 開關 tab、捕捉來源、接受表單輸入。 |
| [`GuardService`](guard.py) | [Tab admission](../README.md#tab-admission)。 |
| [`RunService`](run.py)、[`AnalyzeService`](analyze.py)、[`PostAnalyzeService`](post_analyze.py) | 呼叫 adapter、提交結果並決定終局。數值分析由 adapter 背後的實驗核心負責。 |
| [`LoadService`](load.py) | 將歷史檔交回同一 pane 流程。 |
| [`pane_commit`](pane_commit.py) | [Pane 安裝、遞增版本和退役清理](../README.md#owners)。 |
| [`WorkflowControlFacet`](workflow_control.py) | [Workflow 註冊、草稿與 native run](../README.md#workflow-hosting)。 |
| [`StartupService`](startup.py)、[`ExperimentReloadService`](experiment_reload.py) | 啟動腳本與 RAM workspace 重建。 |
| [`ResultsIndex`](results_index.py)、[`ResultsIndexOwner`](results_index_owner.py) | [掃描、背景索引與已存成果比較](#results-index)。 |

## Results index

[`scan_results`](results_index.py) 可用明填的單段 entry 名稱限制範圍。掃描只讀 `Database/<entry>/runs/`，不開 `result` 或 ledger。歷史身分、角色和開始時間取 `data.h5` metadata；沒有可讀 metadata 也列出圖與 analysis，缺欄留空，不套用目前的 RunMetadata schema。Cfg JSON 直接讀，不查 catalog 或驗實驗 schema；cfg／analysis 搜尋涵蓋未出現在 roles 的 tone 名稱。

`datafile.read_docs` 同一次開檔讀 metadata 和 cfg，壞一份不遮住另一份。檔案錯誤留在 `ResultRun.issues`；無法列舉的項目記入 `ResultsIndex.issues`，不捏造 run。進度計入空目錄和有診斷的 entry，不計普通檔或不存在的指定名稱。

瀏覽器用 `Controller.watch_results_index` 訂閱逐 Database entry 的背景交付；RPC 用 `Controller.query_results` 取得一次新掃描，不取瀏覽器的部分快照。背景索引不取 handle 或硬體 lease。關閉 Controller 時停止並 drain 掃描；合作取消在每個 run 之間檢查，不中斷已開始的檔案 I/O。

`ResultsIndex` 固定已解析的 Database 實體根。讀文件、圖、縮圖 stat 或取得 Open 路徑前重驗根與 run 邊界。只接受索引的 run key 與確切成員，不跟隨越界 symlink。根改指或不再是目錄時拒用舊索引，不自動改綁。`checked_data_path` 只查精確路徑，不讀檔或做 Load admission。索引不建檔、不加鎖、不改作用中 entry。

[`build_comparison`](results_comparison.py) 將保存的 summary JSON 投影為逐 run 比較。身分四欄後按釘選和 JSON 順序合併葉節點路徑；物件 list 以索引列出，parameters 不進表。讀檔交回 `ResultsIndex`，不重新分析或換算單位。瀏覽和 Load 的接縫見 [Qt Results browser](../ui/README.md#results-browser)，架構理由見 [ADR-0092〈Results browser 唯讀檢視〉](../../../../../../docs/adr/0092-experiment-figure-presentation.md#results-browser-唯讀檢視)。

## Run、Load 與 pane 提交

[`LoadService`](load.py) 核對檔內 experiment tag 符合接收 tab 的 adapter，才交 spec 還原 opaque `RunRecord`。可以從任意位置開檔，不拿目前 entry／point 補值，也不新增 Run token 或採集歷史。[ADR-0063〈歷史 Load 與 cfg 版本〉](../../../../../../docs/adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)管持久資料與 Form 的分界。

Load 以檔內 metadata 和 `parameter_snapshot` 還原分析來源。無快照用不含 general、target 或 storage 的空參數，讓分析可用自己的預設；壞快照回含檔名的 `LoadDataError`，保留舊 pane。Load 不先驗完整 RunMetadata；讀 `run_id`、`experiment` 或 `device_snapshot` 不受不相關欄位缺漏影響。Analyze／Interactive 固定 detached metadata 並交 reader 給 draft；Post 沿用 Primary 的 reader，驗證時機見 [Captured device evidence](../writeback/README.md#captured-device-evidence)。晚開 Analyze、Post 或 Writeback 仍取已提交結果的來源；沒有參數來源也不回退到 live session。

Run 通過 admission、啟動前的 gate 檢查後先清理舊 pane；這和失敗時不發布新 record 是兩件事。Run、Load、Analyze 和 Post 用同一 [輸出 planner](../artifacts/README.md#輸出規劃)。歷史命名欄位的 `MetadataFieldError` 只略過預覽；其他 planner 例外經 `OutputPlanningError` 交回 producer。Load 拋回原例外並保留舊 pane；Run 發布沒有輸出預排的新結果，終局見下節。Analyze／Post 記 log 並重試不含規劃的提交，成功才標 `finished`。這不涵蓋展開個別產物路徑時的錯誤。

`TabService.get_snapshot` 從已提交的 Run／Load 組 [tab tooltip](../ui/README.md#experiment-tab-tooltip) 所需的檔案路徑、Run ID 與歷史 Entry／Point，不讀 live 選擇或 Save 收據。歷史選擇不可讀時只略過該段，不增加 Load 拒絕條件。

## Run 證據

`RunService` 在排 worker 前固定 admission 的 `DocumentSetCapture`。Worker 取得 lease 後、呼叫 adapter 前讀所有已連線 driver 的設定各一次。讀取失敗不執行 adapter，也不用 cache 補；無連線裝置時是 `{}`。有 snapshot 與 experiment tag 才由 `RunService` 合成 `RunMetadata`，把裝置證據隨 JSON 附到 `record.metadata`；否則不替換 adapter 回傳的 metadata。結果 pane 保留同一參數快照，稍後選別的 point 不改分析來源。

Run 用自己的 `stop_requested` 記下 GUI Stop 和被接受的 scope cancel，不讀 `StopSignal` 的完成或錯誤事實。Core 回傳後才讀旗標並固定存檔的 `completion`，當時已收到請求才記為 `stopped`。這不判定資料是否完整，也不表示 runtime 的 `stop_condition` 命中。晚到且被接受的 Stop 只更新旗標，不回改 completion。新 Run 或非採集結果替換重設旗標；wire 查法見 [Run scope control](../remote/README.md#run-scope-control)。

發布後才寫 `acquired`。圖表收尾錯誤清空預覽，路徑規劃錯誤留下未預排輸出的結果；兩者都不阻止結果發布後嘗試追加。沒有保存位置的 storage，或回傳文件缺 [`RunMetadata`](../../../../experiment/metadata.py) 的任一必填鍵，就略過。這裡只檢查 key，與 metadata 由誰合成無關。通過門檻後讀取追加需要的欄位；有 `finished_at` 鍵但值為 null 是收尾失敗，不是略過。追加失敗記 log，不補寫。

收尾出錯但資料發布時，Run 終局為 `failed`，GUI、RPC 等待及 recipe 都收到同一句首因與資料已保留、須 Save 的提示；各錯誤仍分別記 log。Core 拋錯或無法發布時沒有新結果、不寫此次 `acquired`，原錯不附資料已保留的提示。為何發布資料後仍可判失敗，見 [ADR-0066〈取消與互動〉](../../../../../../docs/adr/0066-operation-lifecycle.md#取消與互動)。

`RunService` 在終局交付後請 `DeviceService` 背景讀回符合條件的已連線儀器，即使 Run 在 capture 就失敗也一樣。成功更新觀察 cache，失敗保留舊值，不改採集快照、終局或 lease。讀回邊界見 [ADR-0076〈活動資訊與數值讀回〉](../../../../../../docs/adr/0076-device-activity-and-readback.md#活動資訊與數值讀回)。

## 取消

[`OperationControlFacet`](operation_control.py) 直接呼叫 live handle 的取消 hook，不逐個問 service。無 hook 拋 `FailedPreconditionError`，reason 為 `not_cancellable`；已保留的成功或取消終局回原狀態，失敗終局拒絕並附 `operation_failed`。未知或淘汰的 handle 拋 `KeyError`，RPC 投影為 `unknown_op`。Run 與 device setup 合作停止；沒有取消點的 connect 不會中斷。

互動 Analyze 取消時先在 owner thread 呼叫已登記的 unmount，恢復已提交的呈現，再處置 session 和 plots。沒有 callback 就直接處置。卸載失敗只記 log，仍清理並交付 `cancelled`。互動 app 與 frontend 的分界見 [ADR-0067〈Adapter capability 與事件〉](../../../../../../docs/adr/0067-gui-application.md#adapter-capability-與事件)。

## 共用資源與相鄰 owners

[`ports.py`](ports.py) 定義 service 協作的 snapshots 與窄介面。[Package 入口](__init__.py)只在取得公開名稱時匯入實作。共享 session、命令與事實的傳遞見 [ADR-0067〈Session、狀態與協作〉](../../../../../../docs/adr/0067-gui-application.md#session狀態與協作)；操作與硬體 gate 見 [ADR-0066〈問題與決策〉](../../../../../../docs/adr/0066-operation-lifecycle.md#問題與決策)。
