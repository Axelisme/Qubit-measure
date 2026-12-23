---
status: accepted
---

# 0067 — GUI 應用如何組裝核心與前端

## 結論

Qt 與 remote 都透過 app 的公開查詢與命令操作。畫面可以各自呈現，但不能各自留下可提交的業務狀態，否則同一操作可能走兩套驗證與寫入路徑。Measure 如何把遠端命令交給原 owner，見 [ADR-0068〈問題與選擇〉](0068-remote-transport.md#問題與選擇)。整合分析 app 為何不開遠端，以及 agent 要用哪些分析入口，見 [ADR-0075〈L3 跨實驗整合分析〉](0075-agent-interface-layers.md#l3-跨實驗整合分析)。傳輸、連線及 wire 契約見 [ADR-0068〈分層與連線〉](0068-remote-transport.md#分層與連線)及[〈事件與錯誤〉](0068-remote-transport.md#事件與錯誤)。

## GUI callback lifetime

可替換的 editor、row 或 frontend 各有一個 `gui.lifetime.LifetimeScope`，擁有各自的回呼與訂閱。宿主先取得 domain 的關閉許可，再關 scope，成功才銷毀 Qt children。清理失敗也不恢復回呼；已進入的回呼不會被中斷，從可重入的 owner command 返回後須先確認 scope 仍開著。Scope 不關共用 session，也不代替 drain、取消或 operation 終局：這是使用該 session 的 view 關閉，不是 session 結束。清理次序、重試與弱 receiver 見 [GUI callback lifetime](../../lib/zcu_tools/gui/README.md#callback-lifetime-lifetimepy)。`gui-lifetime-no-domain` 禁止生命週期機制依賴 app 或 domain。

**依據。** 使用者 2026-10-25 採用統一 scope，讓停用與釋放不靠各控件自行湊齊。

## Session、狀態與協作

`gui.session` 提供 context、SoC、device、共用操作機制與窄 control ports。Composition 建立及注入；app 不透過 EventBus 或私有 runner 尋找 session。C2 `session-no-app` 禁止 session 反向依賴具體 app；分析 GUI 不因此取得整套量測 session。

先分辨合作是哪一種：查詢走 State 或唯讀契約，命令交擁有寫入權的 service，已提交的變化用 domain fact 通知。Owner 可單向呼叫；只有跨 owner 或共享層與 app 之間需要隔離時才用窄 port。例如共享 dialog 需要 app 提供命令時，只給窄 port，不讓 dialog 認得 Controller。`ContextService` 與 `PredictorService` 直接實作窄 port，由組裝處檢查結構是否相容；已有組合或訂閱邏輯的 facets 保留。Coordinator 只安排觸發、次序及分支，不接管寫入。不維護通用 service tier 表，因為層級不能說明單條依賴的用途；也不把命令集中到 Controller，避免模糊寫入 owner。Port 和 EventBus 不會消除循環依賴。**依據。** 窄 port 的直接實作由 designer 依 2026-10-29 授權代裁，使用者 2026-11-21 追認。

`ContextService` 是 GUI 參數、library、alias 的寫入 owner；文件何時整組切換見 [ADR-0081〈同一種資料不因 global 或 point 分兩套〉](0081-point-data-disk-sync.md#同一種資料不因-global-或-point-分兩套)；單檔提交與安裝的時序、外部改檔的處置分別見[〈磁碟是真相，記憶體是帶 revision 的快取〉](0081-point-data-disk-sync.md#磁碟是真相記憶體是帶-revision-的快取)及[〈外部改檔由 watcher 重載〉](0081-point-data-disk-sync.md#外部改檔由-watcher-重載)；表單和固定 capture 的使用見 [ADR-0065〈Measure tab 的 input 與使用〉](0065-cfg-editing.md#measure-tab-的-input-與使用)，Inspect 如何依選定位置提交，見 [session〈Inspect 的編輯與範本〉](../../lib/zcu_tools/gui/session/README.md#inspect-的編輯與範本)及 [ADR-0089〈共用 Inspect 與來源〉](0089-inspect-document-commit.md#共用-inspect-與來源)。State 的提交及跨執行緒交付見 [ADR-0088〈OwnerScheduler port〉](0088-gui-state-owner-and-versions.md#ownerscheduler-port)。

Measure 由 `pane_commit` 統一 pane 的提交和退役清理，State 交換資料而不執行清理。各 tab 操作不各管一次清理。**依據。** 使用者 2026-10-28 核准這個分工。預覽、提交順序與退役判斷見 [Measure owners](../../lib/zcu_tools/gui/app/measure/README.md#owners)，放行與硬體互斥的分工見 [ADR-0066〈問題與決策〉](0066-operation-lifecycle.md#問題與決策)，Run 終局見[〈取消與互動〉](0066-operation-lifecycle.md#取消與互動)。

## Workflow 嵌入 Measure

Workflow 與 experiment 由同一 Measure 程序承載，借用同一份 session、runner 和 progress。共用 gate 與分開的 lease 見 [ADR-0062〈一個 run 的 operation〉](0062-experiment-workflow.md#一個-run-的-operation)。每個 workflow tab 有自己的 headless owner；遠端如何操作它，見 [ADR-0068〈Workflow 使用同一 measure owner〉](0068-remote-transport.md#workflow-使用同一-measure-owner)。Tab 關閉不接管 session 的硬體或 runner 生命週期。

Ask 如何把同一問題交給 GUI 與 MCP，以及如何驗證答案與續跑，見 [ADR-0095〈Async 協作與控制命令〉](0095-workflow-recipe-cooperation.md#async-協作與控制命令)，取消見[〈顯式 Scope 與取消出口〉](0095-workflow-recipe-cooperation.md#顯式-scope-與取消出口)。Tab 關閉許可、圖和問答的呈現契約見 [Measure〈Workflow hosting〉](../../lib/zcu_tools/gui/app/measure/README.md#workflow-hosting)。

**依據。** 使用者 2026-10-21 裁定共用程序及前述互斥方式，並允許多開 workflow tabs，見[當時的承載選項](../discussions/2026-10-21-workflow-positioning-and-hosting.md)。使用者 2026-10-22 裁定兩組 tabs 用一個按鈕切換，Ask 獨立成頁，不取代 Tunables，見 Git `2227541f5`。分頁的呈現見 [Measure UI〈Workflow tabs〉](../../lib/zcu_tools/gui/app/measure/ui/README.md#workflow-tabs)。

## 動態資源與儀器 adapters

`DeviceService` 管 driver 與未結束的工作，不依賴具體儀器類別。Service 與 Device dialog 共用 `gui.session.devices` 的顯式 catalog。新增儀器時，driver 留在 device；GUI adapter 和專屬 panel 留在 GUI。Service 不靠探索目錄或推定能力取得 adapter；登錄、接管前提、重新連線及 cache 見 [Session〈Device 的註冊、讀值與關閉〉](../../lib/zcu_tools/gui/session/README.md#device-的註冊讀值與關閉)。State 的連線與 cache 只是讀取投影。Workflow 作者預查裝置及資源的範圍見 [ADR-0062〈Capability 與 driver limits〉](0062-experiment-workflow.md#capability-與-driver-limits)。裝置身分見 [ADR-0076](0076-device-activity-and-readback.md#單名稱-registry)，已安裝資源的生命週期見 [ADR-0064〈啟動腳本交付的資源歸 GUI〉](0064-process-startup.md#啟動腳本交付的資源歸-gui)。

**依據。** 使用者 2026-10-19 裁定用 GUI 層 adapter 隔開 service 與具體儀器。

## SoC 連線與模擬來源

Session 透過同一個 SoC owner 安裝、替換及卸載 board。放行與資源釋放見 [Session〈SoC 配對與釋放〉](../../lib/zcu_tools/gui/session/README.md#soc-配對與釋放)。Session 不發布模擬身分，RPC 與 MCP 也不加專用查詢。模擬來源與實際設定檔路徑由啟動組裝方記入 GUI session log，並在交接時提供 log 路徑。無從核對目前安裝時只能說來源未知，不能推定為實機。來源紀錄不提供模型真值，不改放行或保存契約。實驗與 Run 不辨認模擬來源，見 [ADR-0069〈實驗與 Run 不解析模擬來源〉](0069-experiment-core-and-frontends.md#實驗與-run-不解析模擬來源)。

**依據。** 使用者 2026-12-04 要求可查模擬來源與 YAML 位置，但不為此新增 GUI／MCP 通道，見[原生 QICK 模擬邊界的來源日誌裁定](../discussions/2026-12-04-native-qick-simulation-boundary.md)與[核對目前程序及 YAML 的操作步驟](../../zcu_lab/simulation_envs/README.md#查核目前的模擬來源)。

## 獨立 predictor

`simulate` 的 predictor 只處理理論模型參數與 query，不讀容器或檔案。`resources.predictor_file` 擁有檔案格式，session predictor service 以 entry 或明填參數接入。Frontend 不把 lab component 或 alias 當作 predictor 輸入，也不把 dialog 的手動草稿安裝為 Run、Analyze 或 Post 的模型。Fluxdep 交接用[依路徑匯出的 predictor](0072-module-boundaries.md#分析-app-的輸出與寫回)，不建立 component 轉譯層。試算與控件責任見 [Session〈獨立 predictor〉](../../lib/zcu_tools/gui/session/README.md#獨立-predictor)。

使用者 2026-10-19 將控件拆分限定在 `PredictorDialog`。參數編輯與曲線互動分開，因為各有自己的控件及局部狀態；不為拆分引入 Protocol、factory 或 mixin。`PredictorControlPort`、`ModelParams` 與物理 owner 不變，公開行為、文字和版面也不改。原始討論未入庫，見 Git `28fe32144`。

**依據。** 使用者 2026-10-20 裁定理論模型與使用者元件解耦，以檔案交接。Qt-free `PredictorTrial` 的試算分工由 designer 依 2026-10-29 授權代裁，使用者 2026-11-21 追認。實作見 Git `73e00b1f3`。

## Adapter capability 與事件

Framework 定義它消費的 adapter 介面，實驗提供行為與宣告，composition 注入 catalog。能力從 adapter 宣告推得，不由作者另填旗標。GUI 和 remote 用同一能力判斷；宣告了能力不表示資料相容、已具備執行前提或有操作權限。Capability 與 admission 的具體判斷是 agent 的選擇；使用者 2026-11-18 過目並說明只作建議。能力如何由宣告推得，見 [Measure〈Immutable definition values〉](../../lib/zcu_tools/gui/app/measure/README.md#immutable-definition-values)；可執行前提與拒絕順序見 [Measure〈Tab admission〉](../../lib/zcu_tools/gui/app/measure/README.md#tab-admission)。

實驗交付內容和 `RunRecord`，app 不解讀 cfg 或 Result 的內部形狀。Artifact 保存與 writeback 各有 owner，由 app 組裝；`measure-artifacts-no-writeback` 和 `measure-writeback-no-artifacts` 禁止兩者互相匯入，`artifacts-core-no-ui` 禁止 artifact 核心依賴 GUI 或 Qt。**依據。** 使用者 2026-10-14、15 裁定 adapter 交內容、不挑保存格式或路徑；2026-10-22 採用同一 record 交接，避免歷史欄位與資料分開。保存正本與格式分工見 [ADR-0063〈保存目的與 owner〉](0063-persistence-ownership.md#保存目的與-owner)，輸出路徑的決定者見[〈Run 輸出位置與 writer 權責〉](0063-persistence-ownership.md#run-輸出位置與-writer-權責)，Load 與表單輸入的分界及 cfg 相容性見[〈歷史 Load 與 cfg 版本〉](0063-persistence-ownership.md#歷史-load-與-cfg-版本)。Load 隔離 Form factory 失敗的入口見 [Measure〈Sources and workflow〉](../../lib/zcu_tools/gui/app/measure/README.md#sources-and-workflow)。

GUI 顯示的 guide 和示意圖由 adapter 指名，不由框架依位置或檔名猜。**依據。** 使用者 2026-11-30 要求顯式宣告以免維護兩種發現路徑。缺宣告和讀圖失敗的呈現取捨見[Guide 宣告討論](../discussions/2026-11-30-guide-schematic-declaration.md)；`Guide` 的作者介面見 [lab adapter hooks](../../zcu_lab/v2/gui-contracts.md#共用-lifecycle-hooks)。

Measure 的分析都是一次提交：參數送出，算完發布數值、圖與寫回提案，沒有要在圖上操作的分析。日後有實驗需要，重新提案。**依據。** 使用者 2026-12-23 裁定刪除 Measure 的互動分析。原本只有 flux 選線使用；選線改用分析參數後，留著就要維護沒有實驗使用的 session、RPC 與 MCP 工具。

Fluxdep GUI 的互動工具由 app owner 持有已提交 session，Qt 只持有暫時的 pointer preview，命令走同一份 Qt-free Action。C17 `interactive-below-apps` 禁止共用互動層依賴 app 政策；undo 與終局見 [Interactive README](../../lib/zcu_tools/gui/interactive/README.md)。

Domain owner 定義事件類型與具名 payload，只報已提交的事實。App 組裝訂閱，由 GUI coordinator 將 fact 轉成畫面動作，不讓 domain 指名 widget 或重畫範圍。Operation 終局另有自己的 fact，不用它再畫一次同一內容。非同步 SoC 連線、device connect/disconnect、analyze/post failure 和 Save completion 由 service 發布程序內具名 fact，不把 Exception 當錯誤欄位。這些 service 不靠 QObject、Signal 或 Qt parent 發布完成通知，也不加 EventBus 到舊 service signal 的轉接層。Qt adapter 仍可用 signal 派送到 owner thread。Run 和 device setup 使用各自的既有 fact。原變更見 Git `6ed934d1d`，欄位見 [Session events](../../lib/zcu_tools/gui/session/events.py)與 [Measure completion events](../../lib/zcu_tools/gui/app/measure/events/completion.py)。這批 completion facts 不進 remote serializer；一般的 wire 交付方式見 [ADR-0068〈事件與錯誤〉](0068-remote-transport.md#事件與錯誤)；畫面如何派送見 [GUI〈EventBus lifecycle〉](../../lib/zcu_tools/gui/README.md#eventbus-lifecycle)。

## Source catalog reload

`gui.catalog_loader` 管有界的來源清單、載入及固定來源重啟，不知道 Measure Registry 或 workflow。App 提供 catalog builder，負責驗證、admission、發布與 recovery。仍有開著的 workflow tab，就拒絕替換 workflow 附件。Experiment reload 不取得 workflow 草稿的寫入權。已啟動的 workflow run 用自己的 Start capture 與 binding，不從新 catalog 或目前 draft 重建。這讓 loader 可共用而不帶入 Measure 的 UI 或恢復政策。

**依據。** 使用者 2026-10-09 採用共用 source loader、各 app 自建 catalog。載入接縫和 recovery 見 [GUI〈Source catalogs〉](../../lib/zcu_tools/gui/README.md#source-catalogs-catalog_loaderpy)及 [Measure〈Experiment reload〉](../../lib/zcu_tools/gui/app/measure/README.md#experiment-reload)。

## Experiment figure area

圖形區與 tab 的責任見 [ADR-0092〈Experiment figure area〉](0092-experiment-figure-presentation.md#experiment-figure-area)。控件內部的讀圖、切頁與釋放見 [Measure UI 的 `ExpTabWidget` 與 `ExperimentFigureArea` 分工](../../lib/zcu_tools/gui/app/measure/ui/README.md)。

## Results browser 唯讀檢視

索引、資料根與按 Open 時才交給 Load 的分界，見 [ADR-0092〈Results browser 唯讀檢視〉](0092-experiment-figure-presentation.md#results-browser-唯讀檢視)；檔案存取與索引驗證見 [Measure〈Results index〉](../../lib/zcu_tools/gui/app/measure/results.md#results-index)。

## 繪圖與限制

原生 Figure、Plots、Qt canvas 和 host 的持有關係見 [ADR-0092〈圖形產物與呈現〉](0092-experiment-figure-presentation.md#圖形產物與呈現)；執行緒限制見[〈繪圖與限制〉](0092-experiment-figure-presentation.md#繪圖與限制)；排程與釋放見 [GUI plotting](../../lib/zcu_tools/gui/plotting/README.md)。
