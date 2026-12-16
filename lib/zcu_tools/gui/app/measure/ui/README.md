**讀者：** framework-dev。維護 Measure 的 Qt 主窗、tab、繪圖與對話框。

# Measure Qt views

`MainWindow` 將已提交的狀態投影到畫面，命令走控制 facets。`ExpTabWidget` 持有表單、動作、ledger 和訂閱；具體子 widget `ExperimentFigureArea` 持有右側 Figure、Data、Guide 的呈現。它透過具名 callback 讀 tab 的圖，不接收整個 Controller 或 State，見 [ADR-0092〈ExperimentFigureArea〉](../../../../../../docs/adr/0092-experiment-figure-presentation.md#experiment-figure-area)。

## 主窗與對話框

New Tab ▾ 隨目前顯示的 tab 種類列出可開的項目。More ▾ 的切換項目用即將顯示的種類命名。Reload experiments 失敗有 Retry reload；有略過的 tabs 才顯示 Retry skipped tabs。Remote holder 下停用重載和 retry，仍可切 tab 或檢視。Tab 過多時用 Qt 捲動箭頭和全 tab 選單；不能本機編輯時隱藏關閉按鈕。

[`MainDialogRegistry`](main_dialog_registry.py) 供工具列和 [具名視窗 RPC](../remote/README.md#named-dialogs) 使用。MainWindow 在開窗及控制轉移時推送可寫狀態，不由視窗各訂閱 holder；[ADR-0070〈RPC 與 GUI 寫入〉](../../../../../../docs/adr/0070-control-identity.md#rpc-與-gui-寫入)說明誰能修改、modal 如何保護 Local 與 Stop 的例外。

| 入口 | 視窗 |
| --- | --- |
| Entry…、SoC…、Devices…、Inspect… | [Session dialogs](../../../session/ui/README.md) 管理 entry／point、連線和工作文件。Run 或 workflow 佔用 lease 時，Entry 與 SoC 禁送變更，仍可開窗檢視。 |
| Predictor…（Ctrl+P） | 試算和檢視圖表。Remote 不可改 trial、Save as 或用 plot toolbar 的 Customize／Subplots／Save；可平移、縮放和切圖頁。唯讀關窗不寫 cache，還回 Local 保留草稿並重驗編輯條件。 |
| Results browser…（Ctrl+R） | [瀏覽保存成果](#results-browser)，不改作用中 entry。 |
| More ▾ → FAST-DRAG designer… | [設計與預覽](#fast-drag-designer)不用 entry；存檔與註冊另驗可寫性。 |

工具列空間不足時 Predictor 和 Results browser 折入 More，快捷鍵仍可用。共有的 window lifetime 與 modal 例外見 [GUI〈Dialog presentation and lifetime〉](../../../README.md#dialog-presentation-and-lifetime)。

## 表單與動作

FormEditor 將 `TabFormResource.result()` 的診斷與未提交的文字錯誤合併。能對應同一欄位時，以眼前未提交文字為準；未對應的 native 理由仍留在 summary。每個理由只在欄位或 summary 出現，summary 顯示首個沒有可見欄位的錯誤，包括收折、未選欄位及 whole-form error。`run.cfg_error` 隨 `errors_changed` 顯示 `Config invalid: N fields`（單數為 `1 field`）；修完後清空，回到正常 admission。還原原值的拒絕只在狀態列顯示理由，不新增 Run blocker，也不要求確認。依 [ADR-0079](../../../../../../docs/adr/0079-form-field-transitions.md) 處理欄位轉換與拒絕。

Run、Analyze、Post 與 Writeback 投影 [Tab admission](../README.md#tab-admission) 的共用拒絕，Run 的欄位錯誤指回 editor。Domain 放行後，Run 仍依序檢查 editor-local 錯誤、startup 和其他 tab Run；holder 則是另一門檻。送出時仍由 owner 驗和捕捉 cfg。Defaults 確認後才丟棄輸入，如何重建 unavailable history Form 見 [Sources and workflow](../README.md#sources-and-workflow)。

[`AnalyzeFormWidget`](analyze_form.py) 保留無效的 optional scalar 文字，只有空白代表 None。解析或 model 建構失敗顯示具名錯誤，只送 `validity_changed(False)`，不發布 params。有效編輯發布具型別 params 及 `validity_changed(True)`。已填表單的 validity 與 readiness、authority 一起放行 Analyze／Post；未填表單仍依原 readiness，不宣告參數有效。Hydration 不發這兩種訊號；`read_params()` 不可解析時拋 `ValueError`，不能用上一份有效 params 代替。

[`RunLoadDialog`](run_load_dialog.py) 列出作用中 entry 的 `runs/*/data.h5`。列上的開始／結束與 completion 取歷史 metadata，不取 ledger。Metadata 不可讀仍能選檔，列顯示路徑和錯誤；選取不保證通過 Load。輸出列的顯示和重新保存見 [ArtifactSaveCenter](../artifacts/README.md#保存狀態)。

## 圖面與 Data

Run、Analysis、Post 和 Workflow 的具名圖用兩欄圖磚，每頁最多四張。超過四張時顯示上一頁／下一頁及 `i / N`。換頁選該頁第一張，點圖磚改選；重送同一 collection 保留頁次及目前圖。Screenshot 和 current-figure 讀取選取的原生圖。圖磚等比放進完整的 12×9 in Figure，不因磚形重排，指標位置轉回 renderer 座標。互動純讀回圖不改軸位置，詳見 [Measure RPC 的結果與擷取](../remote/README.md#completion-and-provenance)。

`ExperimentFigureArea` 進 Data 時讀目前各 pane 的圖，讀取失敗只清該預覽。每組 stage 用 640×480 縮圖和同一分頁規則，不裁圖。寬畫面兩欄，有三張 stage 卡時 Run 在左、兩個分析在右；窄畫面單欄，一張卡則全寬。長圖名換行。

`View figure`（也可聚焦後按 Space）在同一 Data 頁依原圖幾何渲染，不移動畫布、不存檔。`Back to previews` 或 Esc 回到原卡、頁次和焦點。換圖、離開 Data 或關 tab 時丟棄 raster；draw 重入只交付最新請求的結果。單張 draw 失敗在該處報錯，不封鎖 Save。Run 無結果或收尾繪圖失敗時清除其預覽和閱讀，不切 pane；要確認資料有沒有保留，看 [Run 證據](../services/README.md#run-證據)，不要看縮圖。存檔驗收幾何見 [R7](../../../../../../zcu_lab/v2/figure-style.md#r7在固定存檔幾何檢查版面)。

選 Guide 時右側顯示 adapter 宣告的示意圖。`SchematicView` 在開 tab 時讀一次；大圖等比縮小，小圖維持原尺寸。無宣告顯示 `(no schematic)`；讀不到則記 warning，顯示可選路徑而不阻止開 tab。

## Workflow tabs

`WorkflowTabs` 訂閱 headless facet，遠端開 tab 也會掛載 pane；同名分頁的顯示編號遞增。Status badge 回到作用中的 workflow。`WorkflowPane` 用 FormEditor 顯示 Plan 與 Tunables。Discard 還原最新 accepted input（Start 前用 captured base）並清 editor 內無效文字，只在可編輯且有變更時可按。Stopping 時鎖編輯、Apply 與 Discard。

新的 Ask 切到問題頁。該頁用作者問題與 owner 交的 schema 顯示 JSON 答案欄，送出畫面所顯示的 request ID。`last_exchange` 的 submitted、answered 和 cancelled 分別顯示「回答已提交」、「已回答」、「提問已取消」；已取消不能再答。`active_path` 顯示到第一分岔的路徑，`live_paths` 逐行顯示完整葉路徑；只有一條且與 `active_path` 相同時不重複列。這些事實與 [Workflow RPC](../remote/README.md#workflow-namespace) 共用。

Busy Stop 在 Remote holder 下仍可按，先取回 locked Local 再交給同一 facet；尚無 native Run ID 時回 `Workflow has not started`，不承諾取消尚未接受的 Start。回答和 Tunables 仍須 holder。關 tab 被拒則保留畫面；接受後才解除訂閱、editor 和 timer，再刪子元件。關閉是否允許見 [Workflow hosting](../README.md#workflow-hosting)。

`WorkflowFigures` 將 workflow 和目前 operation 圖放入同一分頁。Follow latest 預設勾選，新圖或 live refresh 會跳到該頁和圖磚；點選圖磚則取消勾選並固定選取。終局 flush 不改焦點。圖名與清理的 owner 見 [Workflow hosting](../README.md#workflow-hosting)。

## Results browser

瀏覽器是獨立視窗，先顯示，再用 [Results index](../services/README.md#results-index) 的逐 entry 交付更新搜尋、篩選及狀態列。隱藏再開保留索引和已交付內容。不可索引項目在 Cannot index 顯示 entry、路徑和原因，不擋健康結果。Metadata 不可讀時 Identity 留空，仍可看圖和 analysis。索引固定的資料根、唯讀與關閉邊界見 [ADR-0092〈Results browser 唯讀檢視〉](../../../../../../docs/adr/0092-experiment-figure-presentation.md#results-browser-唯讀檢視)。

導覽樹在每個 entry 下可依 experiment → point → run 或 point → experiment → run 分組，兩種順序共用焦點歷史。群組顯示每 run 一張代表圖；進 run 後可垂直捲動所有 saved PNG，沒有 PNG 的 run 仍可選。點群組圖進該 run 並選圖；在 run 內點圖開 lightbox。Caption 顯示 short Run ID 和檔名；Esc 或點圖外關閉，隱藏瀏覽器也關閉。瀏覽器在使用快取圖前重驗索引路徑和檔案狀態；失敗顯示檔名和錯誤。

圖的快顯選單可複製路徑／影像或釘選 run；樹上的 run 可釘選或開到分析 tab。Comparison 以 run 為欄、已存 summary 葉與 PNG 檔名為列，圖列缺項留空記號。按圖格前重驗該 run 和確切 PNG；開同一 lightbox，不需要切換 Gallery 焦點。Details 樹縮短深層／長值的預覽，Copy JSON 保留完整選段；日期篩選用 UTC。

Load into analysis tab 才查 catalog。它將索引核對的原生路徑交給標準 Load，成功切到歷史 tab 並帶到前景，失敗留在瀏覽器右側。無法取得分析來源時，歷史 tab 也提示原因。不觸發新量測或 Analyze。Database 根不再指向原來源時，Open 不送 Load，提示重啟 Measure。

## 關閉量測視窗

本機依全部 live handle 和未保存的量測資料決定風險提示；Remote holder 時另有 [Local 確認](../../../../../../docs/adr/0070-control-identity.md#rpc-與-gui-寫入)。`MainWindow._perform_close` 交 `Controller.finish_close()`；逾時由 `_on_drain_decision` 選重試或 teardown，見 [ADR-0066〈Shutdown 與 device 資源〉](../../../../../../docs/adr/0066-operation-lifecycle.md#shutdown-與-device-資源)。程式關窗與本機共用清理；RPC 接受及送回收據的邊界見 [Shutdown receipt](../remote/README.md#shutdown-receipt)。

## Experiment tab tooltip

Top-level 實驗 tab 的 tooltip 顯示目前 Run 或 Load 檔名，能讀到時附原 Entry、Point 和完整 Run ID；只有已記為 Global 才顯示 Global，不拿目前選擇補。Run／Load 新結果與清除資料時一併更新，不需先 Analyze。Label 和 `Run in progress` 仍表示 Run 活動。依據見 [ADR-0092〈呈現規範〉](../../../../../../docs/adr/0092-experiment-figure-presentation.md#呈現規範)。

## FAST-DRAG designer

[`FastDragDesigner`](fast_drag_designer.py) 的具名視窗為 `fast_drag_designer`。設計用 `analysis.fast_drag.design` 回填 I 權重與 β，三張圖由 `analysis.fast_drag.render` 產生；操作及看警示的方法見 [FAST-DRAG 設計指南](../../../../../../docs/fast-drag-guide.md)。手改提交後重畫，N 的箭頭立即重畫。

關窗只隱藏。提交和關閉更新本機 `fast_drag_designer.json`，重開 Measure 恢復草稿，不寫 component。主窗只推 entry 路徑與可寫性。註冊用 `fast_drag_formula_recipe` 和 `ArbWaveformPort.set_formula(overwrite=False)` 寫 [公式資產](../../../../resources/waveform_assets.md#fast-drag-公式資產)。存／載設計用 `resources.fast_drag_design_file`；保存及註冊不覆寫，唯讀 entry 可載入畫面草稿。三個動作都不寫 pulse。

## 錯誤通知

不需回答的錯誤依 holder 呈現。Remote holder 在線時，`DiagnosticNotice` 顯示標題與首行約八秒，完整診斷寫 error log。Details… 開啟完整非模態報告，不隨摘要消失；新錯誤換摘要並重新計時。Local 或 Remote holder 離線時直接顯示非模態報告，須手動關閉。Info 留在狀態列。刪除元件前先停止通知計時器。

**依據。** 使用者 2026-11-02 裁定以 Remote holder 是否在線區分自動關閉與保留的通知，見 Git `a8c7eb66a5`。需要回答的對話框不適用這項分流。
