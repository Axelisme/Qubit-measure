**讀者：** framework-dev。維護 Measure 的 Qt 主窗、tab、繪圖與對話框。

# Measure Qt views

`MainWindow` 將已提交的狀態投影到畫面，命令走控制 facets。`ExpTabWidget` 持有表單、動作、ledger、進度、splitter 寬度和訂閱。右側 `ExperimentFigureArea` 持有 Figure、Data、Guide 的呈現、圖名模型與畫布快取。Tab 的 figure 入口委派給子 widget；Data 預覽透過 tab 可覆寫的公開方法取圖。Child 不接收整個 Controller 或 State，見 [ADR-0092〈ExperimentFigureArea〉](../../../../../../docs/adr/0092-experiment-figure-presentation.md#experiment-figure-area)。

## 主窗與對話框

[`MainWindowToolbar`](main_window_toolbar.py) 的 New Tab ▾ 隨目前種類列出可開項目。More ▾ 在同一顯示區切換實驗與 workflow tabs，選項指名下一種。可重試 catalog 時以 Retry reload 取代 Reload experiments；有略過的 tabs 才顯示 Retry skipped tabs。Remote holder 下停用重載和 retry，仍可切 tab 或檢視。[Tab 列](main_window_tab_list.py)保留 Qt 捲動箭頭和全 tab 選單；不能本機編輯時隱藏關閉按鈕。

[`MainDialogRegistry`](main_dialog_registry.py) 供工具列和 [具名視窗 RPC](../remote/README.md#named-dialogs) 使用。MainWindow 在開窗及控制轉移時推送可寫狀態，不由視窗各訂閱 holder；[ADR-0070〈RPC 與 GUI 寫入〉](../../../../../../docs/adr/0070-control-identity.md#rpc-與-gui-寫入)說明誰能修改、modal 如何保護 Local 與 Stop 的例外。

| 入口 | 視窗 |
| --- | --- |
| Entry…、SoC…、Devices…、Inspect… | [Session dialogs](../../../session/ui/README.md) 管理 entry／point、連線和工作文件。Run 或 workflow 佔用 lease 時，Entry 與 SoC 禁送變更，仍可開窗檢視。 |
| Predictor…（Ctrl+P） | 試算和檢視圖表。Remote 不可改 trial、Save as 或用 plot toolbar 的 Customize／Subplots／Save；可平移、縮放和切圖頁。唯讀關窗不寫 cache，還回 Local 保留草稿並重驗編輯條件。 |
| Results browser…（Ctrl+R） | [瀏覽保存成果](#results-browser)，不改作用中 entry。 |
| More ▾ → FAST-DRAG designer… | [設計與預覽](#fast-drag-designer)不用 entry；存檔與註冊另驗可寫性。 |

工具列空間不足時 Predictor 和 Results browser 折入 More，快捷鍵仍可用，按鈕 tooltip 與選單項目都標出快捷鍵。Footer 在現有寬度內換行，tooltip 與 view snapshot 留全文。共有的 window lifetime 與 modal 例外見 [GUI〈Dialog presentation and lifetime〉](../../../README.md#dialog-presentation-and-lifetime)。

## 表單與動作

FormEditor 將 `TabFormResource.result()` 的診斷與未提交的文字錯誤合併。能對應同一欄位時，以眼前未提交文字為準；未對應的 native 理由仍留在 summary。每個理由只在欄位或 summary 出現，summary 顯示首個沒有可見欄位的錯誤，包括收折、未選欄位及 whole-form error。`run.cfg_error` 隨 `errors_changed` 顯示 `Config invalid: N fields`（單數為 `1 field`）；修完後清空，回到正常 admission。還原原值的拒絕只在狀態列說明拒絕原因及設定未變，不新增 Run blocker，也不要求確認。Refresh 和切 tab 不蓋掉無關狀態文字。依 [ADR-0079](../../../../../../docs/adr/0079-form-field-transitions.md) 處理欄位轉換與拒絕。

Run、Analyze、Post 與 Writeback 透過 `Controller.admit` 投影 [Tab admission](../README.md#tab-admission) 的共用拒絕。Run 的欄位錯誤指回 editor。[`ExpTabWidget`](exp_tab_widget.py) 在 domain 放行後仍依序查 editor-local 錯誤、startup 和其他 tab Run；holder 是另一門檻。Post Writeback 另須有 Post 結果。要查 Defaults 的來源與歷史 Form 重建，見 [Sources and workflow](../README.md#sources-and-workflow)。

[`AnalyzeFormWidget`](analyze_form.py) 保留無效的 optional scalar 文字，只有空白代表 None。解析失敗指出欄位；model 建構失敗在欄位下方顯示原驗證錯誤。兩者都只送 `validity_changed(False)`，不發布 params。有效編輯發布具型別 params 及 `validity_changed(True)`。`clear()` 後 `has_params()` 為 false，只沿用 readiness 和 authority。`sync(None)` 安裝空參數契約，此時 `has_params()` 為 true、`read_params()` 回 `None`。同步後的表單檢查 validity，再與 readiness 和 authority 合併；無效編輯不卸下表單契約。Hydration 不發這兩種訊號；`read_params()` 不可解析時拋 `ValueError`，不能用上一份有效 params 代替。

[`RunLoadDialog`](run_load_dialog.py) 用 `SaveControlPort.list_saved_runs` 列作用中 entry 的 `runs/*/data.h5`。開始／結束與 completion 取歷史 metadata，不取 ledger。Metadata 不可讀仍可選檔，該列顯示錯誤，tooltip 留完整路徑。選取不保證通過 Load；相容性和資料錯誤由 [Load owner](../services/README.md#runload-與-pane-提交)判斷。

## 圖面與 Data

Run、Analysis、Post 和 Workflow 的具名圖用兩欄圖磚，每頁最多四張。超過四張時顯示上一頁／下一頁及 `i / N`。換頁選該頁第一張，點圖磚改選；重送同一 collection 保留頁次及目前圖，Workflow 的 Follow latest 另見下節。[`named_figure_presentation`](named_figure_presentation.py)同步圖名與目前圖磚，不另設可見的圖名選單。Screenshot、實驗 `get_current_figure_for_pane` 和 Workflow `get_current_figure()` 只讀所選原生圖。圖磚將完整 12×9 in Figure 等比置中，不因磚形重排。指標位置轉回 renderer 座標。`tab_interact` 純讀回圖不改軸位置，Qt 尚未重畫時點擊仍對得上。

進 Data 時先讀目前各 pane 的圖，再切頁並排版；讀圖失敗只清該預覽。Stage 用 [`render_figure_preview_png`](../figure_export.py) 的 640×480 縮圖和同一分頁規則，不裁圖。寬畫面兩欄，有三張 stage 卡時 Run 在左、兩個分析在右；窄畫面單欄，一張卡則全寬。長圖名換行。

`View figure`（也可聚焦後按 Space）在同一 Data 頁依原圖幾何渲染，不移動畫布、不存檔。完整 raster 等比置中，長標題換行，不撐寬閱讀面。`Back to previews` 或 Esc 回到原卡、頁次和焦點。圖重新整理、離開 Data 或關 tab 時丟棄 raster；draw 重入只交付最新請求的結果。單張 draw 失敗在該處報錯，不封鎖 Save。Run 無結果或收尾繪圖失敗時清除其預覽和閱讀，不切 pane；要確認資料有沒有保留，看 [Run 證據](../services/README.md#run-證據)，不要看縮圖。存檔驗收幾何見 [R7](../../../../../../zcu_lab/v2/figure-style.md#r7在固定存檔幾何檢查版面)。

選 Guide 時右側顯示 adapter 宣告的示意圖。`SchematicView` 在開 tab 時讀一次；大圖等比縮小，小圖維持原尺寸。無宣告顯示 `(no schematic)`；讀不到則記 warning，顯示可選路徑而不阻止開 tab。

## Workflow tabs

`WorkflowTabs` 訂閱 [workflow tab owner](../README.md#workflow-hosting)，不另管 tab registry；同名分頁的顯示編號遞增。Status badge 回到作用中的 workflow。[`WorkflowPane`](workflow_pane.py) 用 FormEditor 顯示 Plan 與 Tunables，Start 和 Apply 轉交給 facet。Discard 還原最新 accepted input（Start 前用 captured base）並清 editor 內無效文字，只在可編輯且有變更時可按。Stopping 時鎖編輯、Apply 與 Discard。

按鈕由左至右為 Refresh、Defaults、Start。Defaults 和 Refresh 在相同條件下顯示並可按，分頁執行中兩者都不顯示。Defaults 與實驗分頁共用確認文字；取消不讀儀器、不重設。確認後，重設成功才清掉兩份表單的未提交文字。Refresh 或 Defaults 失敗時，未提交文字保留，原因顯示在分頁的訊息列。Workflow 失敗時，訊息列顯示作者例外或背景錯誤的原因，到下次 Start 才清掉；取消與完成不顯示錯誤。來源與草稿的契約見 [Workflow hosting](../README.md#workflow-hosting)。

新的 Ask 切到問題頁，badge 顯示等待回答，從別的 tab 點 badge 可回到 pending Ask。該頁用作者問題與 owner 交的 schema 顯示 JSON 答案欄，送出時帶畫面上那一題的 request ID，不重新查目前 ID。`last_exchange` 的 submitted、answered 和 cancelled 分別顯示「回答已提交」、「已回答」、「提問已取消」；已取消不能再答。`active_path` 顯示到第一分岔的路徑，`live_paths` 逐行顯示完整葉路徑；只有一條且與 `active_path` 相同時不重複列。這些事實與 [Workflow RPC](../remote/README.md#workflow-namespace) 共用。

Busy Stop 在 Remote holder 下仍可按。因 [Start 的 operation ID 不等於 native Run ID](../remote/README.md#workflow-namespace)，尚無 native Run ID 時先回 `Workflow has not started`，不收回控制或取消 pending Start。有 Run ID 才取回 locked Local，再交給同一 facet。回答和 Tunables 仍須 holder。關 tab 被拒則保留畫面；接受後才解除訂閱、editor 和 timer，再刪子元件。關閉是否允許見 [Workflow hosting](../README.md#workflow-hosting)。

[`WorkflowFigures`](workflow_figures.py) 透過 `QtPlotHost` 將 workflow 與目前 operation 圖放入同一分頁。Follow latest 預設勾選，新圖或 live refresh 會跳到該頁和圖磚；點選圖磚則取消勾選並固定選取。終局 flush 不改焦點。圖名與清理的 owner 見 [Workflow hosting](../README.md#workflow-hosting)。

## Results browser

瀏覽器是獨立視窗，先顯示，再用 [Results index](../services/README.md#results-index) 的逐 entry 交付更新搜尋、篩選及狀態列。隱藏再開保留索引和已交付內容。正常 shutdown 先取消並 drain 掃描，再卸下畫面訂閱。不可索引項目在篩選器旁的 Cannot index tooltip 顯示 entry、路徑和原因，不擋健康結果。Identity 的 `entry` 是 Database 資料夾名，不是歷史 entry；原始歷史身分看 Metadata。Identity 的 `point` 留空值；樹與 Comparison 欄首把同一空值顯示為 `Global / unknown`，不假設是 Global。為何先開窗、不從 ledger 補值，以及何時才查 catalog，見 [ADR-0092〈Results browser 唯讀檢視〉](../../../../../../docs/adr/0092-experiment-figure-presentation.md#results-browser-唯讀檢視)。

導覽樹在每個 entry 下可依 experiment → point → run 或 point → experiment → run 分組，兩種順序共用焦點歷史，名稱相同也不跨 entry 合併。群組顯示每 run 一張代表圖；進 run 後可垂直捲動所有 saved PNG，沒有圖的 run 仍可選。點群組圖進該 run 並選圖；在 run 內點圖會改選並開 lightbox。覆蓋層攔住底下的點擊；圖等比置中。Caption 顯示 short Run ID 和檔名；Esc 或點圖外關閉，隱藏瀏覽器也關閉。[`ResultsGallery`](results_gallery.py) 先重驗索引路徑，再比對檔案身分、大小與時間。失敗顯示檔名和錯誤，不能點圖。

圖的快顯選單可複製路徑／影像或釘選 run；樹上的 run 可釘選或開到分析 tab。Comparison 以 run 為欄，分兩區列出已存 summary 葉與 PNG，缺圖用 `—`。點圖格後先重驗該 run 和確切 PNG。成功開同一 lightbox，不需切換 Gallery；失敗回報錯誤，不刷新原 grid。Details 樹縮短深層／長值的預覽，Copy JSON 保留完整選段；日期篩選用 UTC。

Load into analysis tab 才查 catalog。它將索引核對的原生路徑交給標準 Load，成功切到歷史 tab 並帶到前景，失敗留在瀏覽器右側。兩個畫面保留 `analysis_source_issue` 診斷位置，不混入採集摘要；現行 [`LoadService`](../services/load.py) 的成功回覆不填此欄。不觸發新量測或 Analyze。Database 根不再指向原來源時，Open 不送 Load，提示重啟 Measure。

## 關閉量測視窗

本機依全部 live handle 和未保存的量測資料決定風險提示；持權者是 Remote 時，本機關窗另須 [確認](../../../../../../docs/adr/0070-control-identity.md#rpc-與-gui-寫入)，即使 Remote 已離線。`MainWindow._perform_close` 交 `Controller.finish_close()`；逾時可重試，或直接拆訂閱、拒絕 Load 對話框、保存偏好、停 remote 後關窗。強制路徑不再等 drain，也不代表裝置已斷線；晚到 callback 的風險見 [ADR-0066〈Shutdown 與 device 資源〉](../../../../../../docs/adr/0066-operation-lifecycle.md#shutdown-與-device-資源)。程式關窗與本機共用清理；RPC 接受及送回收據的邊界見 [Shutdown receipt](../remote/README.md#shutdown-receipt)。[Auto-align](../../../interactive/flux_pick.py) 用背景 worker，但沒有獨立 operation handle。

## Experiment tab tooltip

Top-level 實驗 tab 的 tooltip 顯示目前 Run 或 Load 檔名，能讀到時附 [已提交結果的歷史身分](../services/README.md#runload-與-pane-提交)；只有已記為 Global 才顯示 Global。新結果或清除資料時更新，不用先 Analyze。Label 和 `Run in progress` 仍表示 Run 活動。依據見 [ADR-0092〈呈現規範〉](../../../../../../docs/adr/0092-experiment-figure-presentation.md#呈現規範)。

## FAST-DRAG designer

[`FastDragDesigner`](fast_drag_designer.py) 的具名視窗為 `fast_drag_designer`。設計用 `analysis.fast_drag.design` 回填 I 權重與 β，三張圖由 `analysis.fast_drag.render` 產生；操作及看警示的方法見 [FAST-DRAG 設計指南](../../../../../../docs/fast-drag-guide.md)。手改提交後重畫，N 的箭頭立即重畫。

關窗只隱藏。提交和關閉更新本機 `fast_drag_designer.json`，重開 Measure 恢復草稿，不寫 component。主窗只推 entry 路徑與可寫性。註冊用 `fast_drag_formula_recipe` 和 `ArbWaveformPort.set_formula(overwrite=False)` 寫 [公式資產](../../../../resources/waveform_assets.md#fast-drag-公式資產)。存／載設計用 `resources.fast_drag_design_file`；保存及註冊不覆寫，唯讀 entry 可載入畫面草稿。三個動作都不寫 pulse。

## 錯誤通知

不需回答的錯誤依 holder 呈現。Remote holder 在線時，[`DiagnosticNotice`](diagnostic_notice.py) 顯示標題與首行約八秒，完整診斷寫 error log。Details… 開啟完整非模態報告，不隨摘要消失；新錯誤換摘要並重新計時。Local 或 Remote holder 離線時直接顯示非模態報告，須手動關閉。Info 留在狀態列。刪除元件前先結束通知的 lifetime scope 與計時器。

**依據。** 使用者 2026-11-02 裁定以 Remote holder 是否在線區分自動關閉與保留的通知，見 Git `a8c7eb66a5`。需要回答的對話框不適用這項分流。
