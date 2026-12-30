---
status: accepted
---

# 0062 — Workflow 執行與 iteration 保存

## 問題與決策

**規則。** 具名 workflow 是一個作者寫的 async 函式。它用 Python 控制量測順序，並用區域變數保存歷史，不向框架交 step state。宿主配備資源，`experiment.workflows.Engine` 管執行與 workflow 紀錄，由作者決定 cfg、分析、校準接受度和結果是否完整。

框架以 `Scope.call` 提供一般 operation 能力，由 `CallContext` 傳入當次資源。獨立的 `experiment.run_core.run_core` 才把取數函式轉接到 core 的 `RunContext` 和 `RunRecord`。這樣 Engine 不必知道 core 的簽名，也不必從 Schedule、buffer 或停止位元猜測資料的完整度。Engine 記 operation facts，作者決定如何處理 core 的原例外。

[Engine 的 operation 入口](../../lib/zcu_tools/experiment/workflows/README.md#operation-與控制)說明資源缺失、回傳型別和 helper；[Facts 與讀取](../../lib/zcu_tools/experiment/workflows/README.md#facts-與讀取)定義 Engine 記什麼。Core 入口與前端分工見 [ADR-0069](0069-experiment-core-and-frontends.md#核心與前端)〈核心與前端〉。

**依據。** 使用者 2026-10-31 裁定 operation 不吞例外，2026-11-01 裁定框架能力、core helper 與 workflow 作者各自負責的三層分工。

## Capability 與 driver limits

**規則。** Workflow 作者可先檢查所需資源並在缺少時立即報錯；未預查的能力在取用時報錯。Engine 不維護 `requires` 宣告，也不承諾事前檢查。框架只做已有能力所能做的防呆，信任作者檢查自己要用的資源。能力檢查不代替 RPC 的 holder 檢查或宿主的硬體互斥，也不授予任何額外的硬體操作權。裝置限制屬於 driver，讓不同呼叫端使用同一份領域檢查。Workflow 宿主不另做 limits policy，也不對 driver 失敗重試或鉗制設定值。[`WorkflowEnv` 的資源屬性](../../lib/zcu_tools/experiment/workflows/env.py)供作者在第一個 operation 前查 SoC、裝置 port 或 context；[Workflow 的裝置操作](../../lib/zcu_tools/experiment/workflows/README.md#operation-與控制)說明如何讀回 native 設定和提交完整 cfg。

Workflow 不必用 Schedule。取數觀察留在取數日誌，不是 operation、摘要、原生 metadata 或 RPC 的事實。[Acquisition facts 的存檔變更](../storage-format-history/2026-10-26-remove-acquisition-facts.md)記 retry 與 early stop 的局部日誌及舊檔處置。

**依據。** 使用者 2026-10-08 裁定由作者決定何時檢查能力，並將儀器限制集中在 driver，不因此改寫既有 device。使用者 2026-10-26 裁定框架只提供工具，不限定作者使用 Schedule。

## 表單 input 與 Engine 普通值

**規則。** Form 宿主保存 expression input，並用同一個宣告的轉接方式把 Start 和 Apply 的輸入轉成 native model。Engine 不處理 expression，只驗證並接受完整 tunables。它先記 journal 才發布新版本，相同值也不比對差異。作者下次讀取 `tun.current` 才看到新值，已捕捉的 cfg 不會隨之更動。Journal 保留每次完整發布；commit 只記作者實際讀過的 revisions。Engine 不用維護第二份表單，也不能從 journal 還原 expression。

宿主只在 Engine 發布成功後接受這次 input；失敗保留可修正的 draft。見 [Measure 的發布與接受接縫](../../lib/zcu_tools/gui/app/measure/services/workflow_tunables.py)及[完整 model、revision 與 journal 的提交契約](../../lib/zcu_tools/experiment/workflows/README.md#宣告與-live-tunables)。單次 experiment tab 的 Form 使用與放行另見 [ADR-0065〈Measure tab 的 input 與使用〉](0065-cfg-editing.md#measure-tab-的-input-與使用)。依形狀還原輸入見 [ADR-0079〈保存與還原〉](0079-form-field-transitions.md#保存與還原)；[Lab 的 draft 生命週期](../../zcu_lab/workflows/forms.md#draft-與來源生命週期)說明表單何時留在工作階段及何時重讀。

**依據。** 使用者 2026-10-16 確認表單與 Engine 分開持有資料，2026-10-18 裁定完整替換，不做逐欄差異比較或記錄。

## 一個 run 的 operation

**規則。** Measure 的 `WorkflowController` 擁有一次 Start 到終局的 binding，GUI 和 RPC 都交給同一 owner。宿主用一個 `OperationRunner` handle、worker 和 workflow lease 呼叫一次 `Engine.execute`。Ask 仍占用同一 worker 與本程序的 lease；Answer 不另啟 worker。Workflow 與單次 Run 使用不同 lease，由同一 gate 互斥；前者等答時也不讓出硬體。SoC 與裝置操作是否受阻，見 [Session 的 gate 互斥規則](../../lib/zcu_tools/gui/session/operations.md#operation-的-lease-與取消)。等原 worker 的作者清理、executor drain 與 owner delivery 完成，才 settle handle、釋放 lease 並允許下一次 Start。本程序的 lease 不仲裁其他 GUI process。另一程序操作儀器不會替本程序刷新快取，也不保證儀器維持在某個值。

子 scope 的 Stop 只要求該 scope 盡快合法結束。作者須停止安排新工作，不能把已設的 token 當成 Engine 拒絕下一次 call 的保證。合作完成的值交給上一層，不重跑。Workflow 根 Stop 是整次 workflow 的緊急停止；已開始的 operation 先完成並記 facts，再由 `ScriptHost` 向作者拋出 `ScriptCancelled`，不交付這次的部分回傳值。真正的執行、清理或提交錯誤仍使 workflow 失敗。這個根 Stop 出口不適用於單次 Measure Run；單次 Run 的終局判準和 Stop 的影響見 [ADR-0066〈取消與互動〉](0066-operation-lifecycle.md#取消與互動)。

Engine 接受顯式 Stop 或未帶序號與 expected 的根取消時，先在 owner 端寫 Stop journal 和 manifest 並記住決定，再送 `ScriptHost` 取消；不在 loop 的控制回呼內寫檔。Host 已 drain 但 Engine 尚未決定終局時，這項 Stop 仍可使 workflow 終局為 cancelled。Engine 把帶序號或 expected 的根請求與其他 scope 請求交給 Host 核對，不寫 Stop 意圖。Measure 不另放寬 Engine 的根 selector。接受 Stop 不等於清理完成。順序、拒絕條件與失敗處理見 [Engine 的 Stop 契約](../../lib/zcu_tools/experiment/workflows/README.md#operation-與控制)。

共用 Ask、正常結束和顯式 scope 的契約見 [ADR-0095〈通用契約只有 ask 與正常結束〉](0095-workflow-recipe-cooperation.md#通用契約只有-ask-與正常結束)及[〈顯式 Scope 與取消出口〉](0095-workflow-recipe-cooperation.md#顯式-scope-與取消出口)。[Measure workflow 宿主](../../lib/zcu_tools/gui/app/measure/README.md#workflow-hosting)說明 draft 與 run 的身分、宿主接線和呈現；[WorkflowController](../../lib/zcu_tools/gui/app/measure/services/workflow_run.py)說明 pending binding 何時才算接受；[ADR-0067〈Workflow 嵌入 Measure〉](0067-gui-application.md#workflow-嵌入-measure)記宿主整合的裁定。

**依據。** 使用者 2026-11-01 裁定 Stop 的 scope 分界與移除 Pause／Resume。Engine 先記 Stop 再通知 Host 的接線見 [Engine 的實作](../../lib/zcu_tools/experiment/workflows/execution.py)；這項接線的裁定者本文沒有記。

## 操作對齊單次 Run

**規則。** Workflow 分頁的同名操作和實驗分頁有相同效果，被拒時也留下相同的狀態。要做得不同，須有 workflow 本身的理由，並在說明該操作的文件寫出來。說不出理由的差異要改成和 Run 一樣。

Start 因此只執行目前草稿。求值、存檔位置與 provenance 都取自分頁已固定的來源；換工作點或改 alias 後，先做 Refresh 或 Defaults 才採用新來源。開啟時還沒有 entry 的分頁沒有來源，Start 和 Run 一樣取當下開著的 entry 和工作點。Start 不帶編輯，要改先編草稿。Refresh 與 Defaults 在 GUI 和 RPC 是同一個動作，更換來源的規則見 [ADR-0065〈固定來源與 Form library key〉](0065-cfg-editing.md#固定來源與-form-library-key)。

例外的寫法以執行中修改 Tunables 為例：Run 執行中不能改表單，workflow 可以，因為它跨多次取數，作者下次讀 `tun.current` 才採用新值，不影響已固定的 cfg。

**依據。** 使用者 2026-12-29 裁定 workflow 的每個行為都對齊 Run，除非有特殊理由，免得使用者意外。

## 裝置讀回

**規則。** Workflow Start 沿用分頁固定的裝置資訊，不重取快取、不逐台讀裝置，也不把快照寫入啟動 journal。每次 `run_core` 在該次 workflow lease 內、呼叫 core 前讀一次全部已連線裝置，不以快取替代。快照交給 `RunRecord.metadata` 與 native saver，不進 operation 或 commit 信封，也不更新 GUI State。讀回失敗的處置見 [Experiment〈擷取 Run 證據〉](../../lib/zcu_tools/experiment/README.md#擷取-run-證據)。

Measure 宿主在 workflow 完成、失敗或取消並交還硬體後，沿用單次 Run 的[背景裝置讀回](0076-device-activity-and-readback.md#活動資訊與數值讀回)。讀回只更新觀察快取，不是 Engine 的終局條件，也不改當次 capture 或保存的 provenance。讀值不承諾跨欄位、跨裝置或跨程序的原子性，也不是硬體復原指令。

**依據。** 使用者 2026-12-15、2026-12-17 裁定由 Measure 宿主在三種終局後讀回。使用者 2026-11-01 確認由 core helper 捕捉裝置快照並放入 record metadata。快照和 metadata 的保存責任見 [ADR-0063〈設定快照與 acquired 事實〉](0063-persistence-ownership.md#設定快照與-acquired-事實)。

## Iteration 目錄與保存責任

**規則。** Engine 提供 `scope.dir`／`iteration.dir`，由 `env.iterations()` 按作者的迴圈逐趟建立 scope。作者挑選要存的資料與檔名，再以同步的 `scope.commit(record)` 把具名引用和結果摘要提交一次。Completed 只代表 operation 返回，不能證明資料完整、已保存或檔案仍在。作者選擇保存用的 completion。根取消時作者也可在 finally 提交已取得的成果。

Engine 擁有 manifest、journal 和逐 scope 的 `record.json`。先 flush journal 才寫提交副本；副本失敗不撤回 point。整次 run 的 `summary.json` 不是這筆提交的副本。作者擁有 native 檔案與圖，框架不追蹤、清理或回滾它們，也不提供從已存成果跨程序續跑。分開保存兩類資料，讓框架不用解讀每種 workflow 的資料格式及中斷語意。[Record 與目錄](../../lib/zcu_tools/experiment/workflows/README.md#record-與目錄)記檔名與提交順序，[Facts 與讀取](../../lib/zcu_tools/experiment/workflows/README.md#facts-與讀取)記 reader 的限制；[Lab 的保存](../../zcu_lab/workflows/definitions.md#native裝置與前端邊界)記 saver 如何使用 capture 與 completion。Native 正本與 metadata 的 owner 見 [ADR-0063〈保存目的與 owner〉](0063-persistence-ownership.md#保存目的與-owner)。

**依據。** 使用者 2026-10-12 裁定框架給目錄，作者自行保存，不做框架層檔案發布保證；2026-11-01 確認 caller 明選 completion。

## 獨立 workflow 轉換工具

**規則。** 每個 workflow 各自提供轉換工具，輸入是已提交的 point 和它明示引用的 native 檔案。Reader 不掃 leftover 檔重建 commit，不用 live GUI，也不靠 journal 恢復執行。不同 workflow 的科學型別和輸出用途不同，不做通用 dispatcher；GUI、RPC、MCP 不提供匯出入口。工具依指定目的地輸出，不另提供 merged 檔。[各 workflow 的轉換契約](../../zcu_lab/workflows/definitions.md#獨立-run-轉換)列出支援的目的地、欄位與失敗回報。

**依據。** 使用者 2026-10-12 裁定轉換屬於各 workflow，2026-10-25 裁定不保留 merged 輸出。

## Workflow 與 operation 圖各自持有

**規則。** 框架提供 `env.plots`，workflow 擁有趨勢圖的資料、畫法與更新時機。宿主不輪詢 commit 來重畫，框架也不把圖限制在已提交的資料或代作者保存圖。Operation 圖與 workflow 圖分開，宿主管理呈現和生命週期，不承接科學投影。[Measure 的 workflow 圖形接線](../../lib/zcu_tools/gui/app/measure/README.md#workflow-hosting)記圖群的顯示和釋放；前端責任見 [ADR-0092](0092-experiment-figure-presentation.md#圖形產物與呈現)〈圖形產物與呈現〉。

**依據。** 使用者 2026-10-12 裁定趨勢圖由 workflow 自己決定；2026-10-22 裁定 operation 圖的宿主邊界。

## 依賴方向

`.importlinter` 的 C8 禁止底層能力依賴上層實驗框架或前端，C9 禁止 `zcu_tools` 頂層兄弟套件形成循環，C12 禁止 `datafile` 等穩定工具依賴 Program 或 Device 等有狀態模組，C16 禁止框架匯入使用者實驗。C18 禁止 workflow 執行依賴前端或 Qt；`workflow-science-no-frontends`、`workflow-export-science-no-frontends` 與 `trend-science-no-frontends` 禁止對應 Lab 科學程式依賴前端。宿主可注入能力，Engine 不反向依賴宿主。
