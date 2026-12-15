**讀者：** framework-dev、agent。依主題查找架構決策及其依據。

# 架構決策索引

決策寫法、依據與收錄判準見[文件規範〈使用者決策的引用〉](../documentation.md#使用者決策的引用)；維護連結與搬移見[〈文件之間的關聯〉](../documentation.md#文件之間的關聯)。想查當時比較過的方案，從[討論紀錄索引](../discussions/INDEX.md)進入。

## 格式規定

有編號的正文標題用 `NNNN — 標題`，無編號的草稿與退役提案保留原標題。狀態只記在 YAML frontmatter；日期以原文為準，不用入庫日期代替裁定日。

程式碼註解與記憶檔以 `ADR-NNNN` 引用。引用另一篇 ADR 的特定規則時連到該節。節名保持穩定；必須更名時，同批更新入鏈。ADR 規定 package 依賴方向時，必須有 `.importlinter` contract 檢查；[ADR 正文如何引用 `.importlinter` contract](../documentation.md#每種事實只寫在一處)見文件規範。

## 模組分層與組合根

- [0072 — 框架、實驗室與組合根的依賴方向](0072-module-boundaries.md)：查新程式碼的 package 定位、lab 與框架的依賴方向，以及模擬子模塊的 import 邊界；[可執行投影](0072-module-boundaries.md#可執行投影)列 import contract 代號與方向。

## 並行、操作與應用生命週期

- [0064 — GUI 啟動組裝與資源交接](0064-process-startup.md)：查 Measure 如何選啟動腳本、接管資源及關閉程序。
- [0066 — Operation 的放行、終局與關閉](0066-operation-lifecycle.md)：查操作放行、硬體 lease 與佔用、取消、終局及關閉。
- [0067 — GUI 應用如何組裝核心與前端](0067-gui-application.md)：查共用 Session、GUI 與 remote 的命令入口、事件投影及 catalog 重載。
- [0076 — 裝置身分與觀察](0076-device-activity-and-readback.md)：查 driver 的註冊、改名、活動狀態與量測後讀回。
- [0088 — GUI State 的 owner 序列與資源版本](0088-gui-state-owner-and-versions.md)：查背景結果如何交回 State owner，以及哪些資源有版本。

## 表單、編輯與寫回

- [0008 — Writeback 提案與提交](0008-cfg-editor-session.md)：查寫回提案、Apply 選目的地與提交失敗的處置。
- [0037 — Session 即時 scalar 查詢](0037-measure-gui-value-lookup-resolve-once.md)：查 Session 的唯讀 scalar provider 與 resolve-once 查詢。
- [0065 — Measure 表單的固定來源與 Run 交接](0065-cfg-editing.md)：查 Measure 表單何時固定或更換來源，以及 Run 接受哪份輸入。
- [0073 — Measure 表單的推導與初值](0073-measure-form-derivation.md)：查從 typed cfg 建立表單、推導初值及選用 library 範本。
- [0079 — Form 草稿的狀態、編輯與還原](0079-form-field-transitions.md)：查共用 Form 的欄位轉換、具名元素、編輯及草稿還原。
- [0089 — Inspect 編輯如何提交工作文件](0089-inspect-document-commit.md)：查 Inspect 的隱式提交、外部改檔後如何處理編輯衝突，以及 Global／point 的編輯範圍。

## 遠端傳輸、控制權與 Agent

- [0068 — Measure 的遠端傳輸與 RPC 契約](0068-remote-transport.md)：查 RPC 與 MCP 的分工，以及連線、方法、等待、事件及錯誤。
- [0070 — Measure 控制權與本機唯讀](0070-control-identity.md)：查 holder 的交接、本機唯讀與遠端命令的權限。
- [0075 — Agent 的操作層級與工具介面](0075-agent-interface-layers.md)：查 Agent 如何選操作層級與工具，以及改檔、草稿和寫回的入口。

## 保存與同步

- [0063 — Run 歷史資料的身分、快照與保存](0063-persistence-ownership.md)：查 Run 的身分、歷史快照、writer 分工、Load 與實驗 cfg 版號。
- [0080 — datafile 通用容器](0080-datafile-generic-container.md)：查不帶實驗語意的資料容器、版號及選讀介面。
- [0081 — Global 與 point 工作文件的磁碟同步](0081-point-data-disk-sync.md)：查 Global 與 Point 文件組、alias、revision，以及外部改檔何時重載。
- [0082 — Component flux frame](0082-component-flux-frame.md)：查 flux frame 的 offset、帶符號的週期，以及寫入與歷史讀取。
- [0087 — 資料同步自行偵測變更](0087-data-sync-change-detection.md)：查資料同步如何判斷變更，以及同步工具與 rclone 的分工。
- [0090 — 工作文件內容的驗證與明確升級](0090-working-document-validation.md)：查工作文件的內容驗證、局部投影及顯式升級。
- [0091 — Ledger 只記已發生的事實](0091-records-ledger.md)：查 ledger 與 MCP call log 記什麼，以及程式可否以紀錄決定行為。

## 實驗、Workflow 與取數

- [0062 — Workflow 執行與 iteration 保存](0062-experiment-workflow.md)：查 Workflow Engine 的 operation、Stop 入帳與每輪保存。
- [0069 — 實驗核心與前端的執行契約](0069-experiment-core-and-frontends.md)：查 Experiment Core 與各前端的執行分工、Notebook 中斷及部分結果。
- [0074 — Readout 模組的設定與校準](0074-flat-readout-module.md)：查 Readout module 的 tone、校準、classifier 與 QICK 投影。
- [0083 — Program 發射與 timeline 編譯](0083-program-macros-and-timelines.md)：查 Program 宣告、首發等待、timeline、ADC 讀取計數及模擬輸入。
- [0092 — 實驗圖形與結果的前端呈現](0092-experiment-figure-presentation.md)：查前端圖形與摘要、誤差棒、圖形保存及歷史結果瀏覽。
- [0093 — 逐發取數的歸約與遮罩](0093-acquisition-reduction-and-masks.md)：查逐發 IQ 統計、herald 遮罩與 rounds 歸約。
- [0095 — Workflow 與 recipe 的協作與取消](0095-workflow-recipe-cooperation.md)：查 Workflow 與 recipe 作者如何 await、發 Ask，以及取消如何跨 scope 交付。

## 分析、演化與模擬

- [0071 — Coherence 的頻率、時間與損耗單位](0071-coherence-units.md)：查頻率、時間、損耗單位與兩種 T1 的使用範圍。
- [0078 — Evolution 的公開邊界與選路](0078-evolution-module-boundary.md)：查演化的公開介面、選路、guard、合法 density、共用浴與同次 acquire 重用。
- [0084 — 模擬 request 的整數時基](0084-simulation-integer-time-base.md)：查模擬 request 的整數 tick、時間換算與 round 時長。
- [0085 — 共用擬合數值的 owner](0085-numerical-fitting-owners.md)：查由 fitting 維護的共用數值工具、RB seed 間統計及 lab 的分析責任。
- [0086 — 模擬器的支援範圍與准入](0086-simulator-charter.md)：查模擬器的用途、各環境的機制支援、變更所需的物理與成本證據。
- [0094 — 模擬讀出的投影、訊號與取樣](0094-simulation-readout.md)：查中途投影、raw 的所有權與 plan 壽命、ADC 配窗及重現。
- [0096 — 模擬數值的精度與效能驗證](0096-simulation-validation.md)：查數值參考解、特徵場景與完整 Run 的量測分工、速度、精度和 family 去留。
- [0097 — 模擬環境的組裝與每輪輸入](0097-simulation-environment.md)：查模擬環境的 Python 組裝、[不經 GUI 的啟停](0097-simulation-environment.md#獨立模擬的組裝與清理)、[每輪輸入與真值的存取](0097-simulation-environment.md#每輪輸入)，以及 FTF Stop 和診斷。

## 局部契約與維護入口

- [Plotting](../../lib/zcu_tools/plotting/README.md)：繪圖工具的操作與更新介面。
- [Fluxdep](../../lib/zcu_tools/analysis/fluxdep/README.md)：磁通依賴分析的輸入及輸出。
- [Fitting](../../lib/zcu_tools/analysis/fitting/README.md)：共用擬合函式的數值介面。
- Fluxonium 預測：[呼叫介面](../../lib/zcu_tools/simulate/fluxonium/README.md#predictpy--fluxoniumparams-與-fluxoniumpredictor)查躍遷頻率與矩陣元；[計算引擎](../../lib/zcu_tools/simulate/fluxonium/README.md#predictionpy--fluxoniumprediction-engine)查批次、快取與 fallback。
- [Waveform 資產](../../lib/zcu_tools/resources/waveform_assets.md)：任意波形的儲存與引用。
- [模擬器維護流程](../../lib/zcu_tools/simulate/maintenance.md)：修改模擬器時，從確認範圍到更新證據的工作順序。
- [本 repo 的工作環境限制](../../CLAUDE.md#3-使用正確環境)：查 Python 環境與 worktree 的適用範圍。

## 草稿

這些頁面是尚未實作的方向，是否已裁定見各篇的依據。

- [模擬器另發安裝套件](draft/simulator-standalone-package.md)：查拆包前提及待定的發佈範圍；[不開 GUI 的現行用法](0097-simulation-environment.md#獨立模擬的組裝與清理)不屬於拆包提案。
- [演化算法的剩餘共用浴遷移](draft/evolution-routing-and-bath.md)：查留用 family 接上共同浴的條件與順序。
- [GUI 訂閱端的事件收合](draft/remote-event-coalescing.md)：同 tick 的畫面更新如何去重。
- [共用 shutdown 逾時與 quiescence](draft/shutdown-quiescence.md)：擬讓共用 driver 處理逾時及無 handle 工作；[現行 Measure 關閉行為](0066-operation-lifecycle.md#shutdown-與-device-資源)另查。
- [GUI 連線失敗與 factory 清理](draft/gui-device-disconnect.md)：查連線失敗時 registry 和 GUI factory 的清理責任；不涵蓋一般斷線。
- [Timeline 迴圈的 Continue／Break](draft/control-flow-completeness.md)：跳過本輪剩餘步驟與離開迴圈的設計。

原模擬環境草稿有[後繼文件導覽](draft/simulation-environments.md)，串起環境組裝、編譯交接、讀出、演化與驗證的現行規則，並保留早期 FTF 原型的連結。

## 退役

以下按編號或主題查歷史設計，不是現行契約。查現行做法先用上方的主題索引。部分條目有接替連結；更完整的接替脈絡見各歷史文件。

- [0001 — Domain guard 與 OperationLease 分離](retired/0001-permit-lease-typed-guard.md)：現行[領域放行與 lease](0066-operation-lifecycle.md#問題與決策)。
- [0002 — 並發感知：資源版本表與 off-main blocking handler](retired/0002-version-table-async-handle-off-main.md)：現行[資源版本](0088-gui-state-owner-and-versions.md#資源版本表)、[RPC 為何在 owner 外等待](0068-remote-transport.md#method-與一致性)與[操作終局](0066-operation-lifecycle.md#取消與互動)。
- [0003 — Shutdown coordinator](retired/0003-shutdown-coordinator-and-registry-cancel.md)：現行[共用關閉回呼與 Measure 留窗分工](0066-operation-lifecycle.md#shutdown-與-device-資源)。
- [0004 — Service dependency three questions](retired/0004-service-dependency-three-questions.md)：現行 [Service 的查詢、命令與事件](0067-gui-application.md#session狀態與協作)。
- [0005 — Service roles](retired/0005-service-roles-ddd-hexagonal.md)：現行 [Session 與 Service 協作](0067-gui-application.md#session狀態與協作)。
- [0006 — ModuleLibrary／MetaDict 的單一寫入權](retired/0006-single-ml-md-write-authority.md)：現行[跨 owner 寫入](0067-gui-application.md#session狀態與協作)與 [cfg 轉換](0065-cfg-editing.md#measure-tab-的-input-與使用)分開查。
- [0007 — Device state lives in State](retired/0007-device-state-to-state-ssot.md)：現行[動態儀器與 adapter](0067-gui-application.md#動態資源與儀器-adapters)和[保存 owner](0063-persistence-ownership.md#保存目的與-owner)分開查。
- [0009 — Spec/Value fluent + LiteralSpec lock](retired/0009-spec-value-fluent-and-literal-lock.md)
- [0010 — Complete value tree](retired/0010-value-tree-complete-none-for-empty.md)
- [0011 — Finished-cfg validation](retired/0011-cfgschema-validate-boundary.md)
- [0012 — Context-free measure definition](retired/0012-cfgbuilder-value-layer-fluent-assembly.md)
- [0013 — Remote adapter second view](retired/0013-remote-adapter-as-second-view.md)
- [0014 — Shared GUI transport](retired/0014-gui-shared-transport-layer.md)
- [0015 — GUI memento caretaker](retired/0015-persistence-caretaker-memento-single-file.md)
- [0016 — notebook liveplot auto close](retired/0016-notebook-liveplot-auto-close-default.md)：現行[圖的完成、保留與釋放](../../lib/zcu_tools/plotting/README.md#完成與保留)。
- [0017 — Worker-thread plotting](retired/0017-worker-thread-plotting.md)：現行[前端繪圖分工](0092-experiment-figure-presentation.md#繪圖與限制)。
- [0018 — Autofluxdep resolver builder](retired/0018-autofluxdep-orchestrator-requirement-resolver-builder-currying.md)
- [0019 — Operation facets](retired/0019-operation-facets-and-execution-strategy.md)
- [0020 — Shared session core](retired/0020-session-core-shared-layer.md)
- [0021 — Event ownership domain modules](retired/0021-event-ownership-domain-modules.md)
- [0022 — Worktree coordination](retired/0022-agent-coordination-worktree.md)
- [0023 — Cooperative interrupt feedback](retired/0023-cooperative-interrupt-feedback-wakeup.md)
- [0024 — Agent launch UI retirement](retired/0024-embedded-agent-session-architecture.md)
- [0025 — Cross-thread interaction channel](retired/0025-cross-thread-interaction-channel.md)
- [0026 — OperationRunner and ports](retired/0026-operation-abstraction-runner-scope-ports.md)
- [0027 — Experiment data persistence](retired/0027-experiment-data-persistence-native-labber-axes-list.md)：現行[量測正本與衍生輸出](0063-persistence-ownership.md#保存目的與-owner)。
- [0028 — Fluxdep analysis kernel](retired/0028-fluxdep-analysis-kernel.md)：現行 [Fluxdep 頻譜分析流程](../../lib/zcu_tools/analysis/fluxdep/README.md#quick-start-fit-a-fluxonium-spectrum-in-a-script)。
- [0029 — Fluxonium prediction engine](retired/0029-fluxonium-prediction-engine.md)：舊引擎設計；現行[快取與 fallback 契約](../../lib/zcu_tools/simulate/fluxonium/README.md#predictionpy--fluxoniumprediction-engine)。
- [0030 — Arbitrary waveform optional recipe](retired/0030-arbitrary-waveform-asset-optional-recipe.md)
- [0031 — Formula recipe segments](retired/0031-formula-recipe-complex-segments.md)
- [0032 — Waveform reference time axis](retired/0032-arbitrary-waveform-reference-time-axis.md)
- [0033 — Waveform reference lifecycle](retired/0033-arbitrary-waveform-delete-no-reference-scan.md)
- [0034 — ArbWaveformDatabase repository](retired/0034-arb-waveform-database-shared-asset-repository.md)
- [0035 — MCP failures use tool errors](retired/0035-arb-waveform-mcp-failures-use-tool-errors.md)
- [0036 — Adapter capability contract](retired/0036-adapter-capability-contract-validated-at-import.md)
- [0038 — Executor ResultTree](retired/0038-executor-result-tree.md)
- [0039 — QubitParams JSON owner](retired/0039-qubit-params-json-owner.md)
- [0040 — Autofluxdep run artifact](retired/0040-autofluxdep-run-result-artifact.md)
- [0041 — Autofluxdep feedback framework](retired/0041-autofluxdep-feedback-framework.md)
- [0042 — Autofluxdep feedback confidence reversion](retired/0042-autofluxdep-feedback-confidence-reversion.md)
- [0043 — Autofluxdep runtime cfg override plan](retired/0043-autofluxdep-runtime-cfg-override-plan.md)
- [0044 — GUI process runtime](retired/0044-gui-process-runtime.md)：現行[各 app 的組合根與共用程序機制](0064-process-startup.md#結論)。
- [0045 — Shared GUI cfg core](retired/0045-shared-gui-cfg-core-ownership.md)
- [0046 — Shared cfg lowering ports](retired/0046-shared-cfg-lowering-ports.md)
- [0047 — Expected errors](retired/0047-typed-expected-error-taxonomy.md)
- [0048 — Domain event facts and View reactions](retired/0048-domain-event-facts-and-view-reactions.md)
- [0049 — Lazy push](retired/0049-subscriber-aware-lazy-push.md)
- [0050 — Canonical cfg binding paths](retired/0050-canonical-cfg-binding-paths.md)
- [0051 — Program cfg shape catalog](retired/0051-canonical-program-cfg-shape-catalog.md)
- [0052 — Event meta 與多前端 attribution](retired/0052-event-meta-and-frontend-attribution.md)：查舊事件歸因設計、接替規則與事件收合草稿。
- [0053 — Owner scheduler seam 與 hardware gate presence](retired/0053-owner-scheduler-and-gate-presence.md)：現行[排程](0088-gui-state-owner-and-versions.md#ownerscheduler-port)、[佔用](0066-operation-lifecycle.md#hardware-gate-presence)與[完成事件](0067-gui-application.md#adapter-capability-與事件)。
- [0054 — Resonance multiplicative amplitude background](retired/0054-resonance-multiplicative-amplitude-background.md)
- [0055 — Route-scoped resonator electrical delay](retired/0055-route-scoped-resonator-electrical-delay.md)
- [0056 — Resonance phase curvature and rational initializer](retired/0056-resonance-phase-curvature-rational-initializer.md)
- [0057 — RecordTable v2](retired/0057-flat-sampletable-v2-coordinate-contract.md)
- [0058 — Registry-owned disconnect](retired/0058-registry-owned-visa-session-disconnect.md)：現行[registry 的斷線與關閉分工](0076-device-activity-and-readback.md#單名稱-registry)。
- [0059 — MCP RPC catalog](retired/0059-measure-mcp-rpc-channel.md)
- [0060 — Measure agent interface](retired/0060-measure-agent-interface-shared-gui-view.md)
- [0061 — Measure interactive plugin session](retired/0061-measure-interactive-plugin-session.md)
- [0077 — Numerical candidates、plan ownership 與 checked replay](retired/0077-numerical-plans-and-replay.md)：現行[演化公開介面](0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)與[選路分工](0078-evolution-module-boundary.md#內部允許實質耦合dispatch-擁有決策知識)。
- [移除 Domain guard 的 typed Permit](retired/typed-permit-proof.md#現況)：查退役 ADR-0001 當時如何改用直接檢查。
- [Operation handle 舊模型](retired/operation-handle.md#2-operation-handle歷史設計)：退役 ADR-0002 的 handle 摘錄。
- [Cfg 編輯模型的局部取代範圍](retired/cfg-editing-replacement-scope.md#局部取代範圍)：原 ADR-0065 的編輯規則由 [ADR-0079](0079-form-field-transitions.md#決策狀態與問題)接替。
- [Measure 表單推導的局部取代範圍](retired/measure-form-derivation-replacement-scope.md#局部取代範圍)：原 ADR-0073 的編輯規則由 [ADR-0079](0079-form-field-transitions.md#決策狀態與問題)接替。
- [Pydantic 表單、輸入與宿主提交](retired/pydantic-form-tool.md)
- [量測成果 Artifact、設定快照與讀回](retired/artifact-persistence.md)：現行[設定快照](0063-persistence-ownership.md#設定快照與-acquired-事實)、[歷史讀回](0063-persistence-ownership.md#歷史-load-與-cfg-版本)與 [GUI adapter 責任](0067-gui-application.md#adapter-capability-與事件)。
- [Cfg 編輯接縫與使用邊界](retired/cfg-editing-boundaries.md)
- [Cfg 資源公開契約與同步發布](retired/cfg-resource-contract.md)
- [具名 workflows 與可丟棄的步驟執行](retired/workflows-engine.md)
- [Autofluxdep 逐項宣告依賴與 predictor 載入](retired/autofluxdep-explicit-dependencies.md)
