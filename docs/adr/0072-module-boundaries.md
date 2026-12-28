---
status: accepted
---

# 0072 — 框架、實驗室與組合根的依賴方向

## 結論

按能力的 owner 放置程式碼。呼叫端需要另一個模組的能力，就擴充那個 owner，不在原處重做。例如由 `datafile` 驗 Labber 容器版面，不在實驗框架另寫一份驗證。新的依賴必須符合[可執行投影](#可執行投影)，已記帳的例外不是先例。Package 定位出自 2026-10-04 的使用者討論；表格也納入後續接縫，新增的裁定分別記在下文。

## 模組定位

先看程式碼要理解什麼，再看誰會呼叫。表中的短名稱是 `zcu_tools` 的直屬 package，另標 repo 的目錄除外。

| 要放的程式碼 | Owner | 分界 |
| --- | --- | --- |
| Native／Labber 等量測檔的格式、通道型別、metadata 編碼與容器驗證 | `datafile` | 實驗 metadata 的欄位語意與 typed 驗證，以及保存位置和批次，不在這裡。見 [ADR-0063](0063-persistence-ownership.md#設定快照與-acquired-事實)。 |
| 儀器 driver、I/O、連線資源及登記 | `device` | 實驗決定何時操作與儀器角色；GUI 操作用公開命令，活動標記只讀投影，見 [ADR-0076〈GUI 觀察與標記〉](0076-device-activity-and-readback.md#gui-觀察與標記)。歷史快照的解讀與換算分工見 [ADR-0082〈量測 writeback 與獨立分析匯出〉](0082-component-flux-frame.md#量測-writeback-與獨立分析匯出)。 |
| QICK 板子設定、程式編譯、取數及 arb envelope | `program` | 運用呼叫端提供的板子 profile；不保存參數或資產，也不硬編時脈或通道設定。 |
| QICK 遠端連線能力 | `qick_remote` | 不制定 GUI 的 RPC 契約。 |
| 可重用的分析、擬合與模型自己的公開 renderer | `analysis` | 不負責讀量測檔或替實驗決定如何作圖；分析工作檔由 `resources` 讀寫。 |
| 具名 Figure、圖的 owner 更新機制與共用診斷圖 | `plotting` | 不重算分析或定義 lab 的 live 圖樣式。 |
| 數值模擬、共用 acquisition 邊界、凍結數值的 codec、背景編譯的目標 | `simulate` | 不讀量測檔或自行載入使用者的裝置佈局與環境設定；模型由呼叫端提供。 |
| 具體環境、裝置組裝、環境讀出規劃、背景編譯的啟動與等待 | `simulators` | 使用 `simulate`，不搬走通用演化、ADC、bath 或元件 Hamiltonian。 |
| 參數、library、entry、分析工作檔和 waveform 資產的儲存與 I/O | `resources` | 管 YAML／JSON／CSV 和資產 formula，不解讀量測檔，也不組 QICK 執行流程。 |
| 共用且無狀態的表示、格式與轉換 | `core` | 樣本驗證、雜湊及編解碼在這裡；檔案 I/O、formula 與硬體不在這裡。 |
| 配置 schema 與多個有狀態模組共用的依賴契約 | `cfg_model` | 定義值和 Protocol，不執行 I/O。 |
| 與實驗無關的進度列 | `progress_bar` | 不管理工作終局。GUI 進度的配置與清理由 [ADR-0066〈Runner 與工作 owner〉](0066-operation-lifecycle.md#runner-與工作-owner)分工。 |
| 不能歸入其他 owner 的通用工具 | `utils` | 有明確 owner 時不用 `utils`。 |
| 實驗介面、RunSpec、AxesSpec、RunContext、RunRecord、runtime 及註冊 | `experiment` | 不擁有檔案格式、具體實驗或前端。 |
| GUI session、表單、app 核心與視圖組裝 | `gui` | 框架定義它消費的接縫，不攜帶實驗室宣告。 |
| Notebook 專用接縫 | `notebook` | 通用分析回到 `analysis`，具體實驗在 lab。 |
| MCP server 框架與應用契約的投影 | `mcp` | 不放具體 recipe，也不從 Qt 視圖派送命令。 |
| 實驗、元件、workflow、recipe、前端附件 | repo `zcu_lab/` | Lab 注入宣告；框架不直接取得實驗室定義。Recipe 不注入，由呼叫端在執行時給[檔案路徑](0075-agent-interface-layers.md#用路徑執行-recipe)。 |
| CLI 的 GUI／MCP 啟動與注入 | repo `apps/`、`mcp_servers/` | 可重用的框架與 lab 實作不放在組合根。 |
| 獨立使用者入口、開發檢查與量表、一次性轉換 | repo `scripts/`、`tools/`、`migrations/`，依序各管一類 | `scripts/` 不供其他模組依賴；runtime 不讀離線遷移。 |

物件若不依賴 Qt 或 GUI 狀態、又有 GUI 以外的呼叫端，按兩支規則選位置：

- `notebook`、`mcp` 框架本身或下層能力模組需要它時，放到所屬能力模組。例如 `resources.entry` 擁有 Notebook 也要用的 alias 語法。只因某個 lab recipe 經 MCP 執行，不代表 MCP 框架需要它。
- 只服務某個 GUI app 流程，且 GUI 以外只有腳本、agent 或 `zcu_lab` 需要，就放該 app 的 `core`。它不匯入 Qt、GUI State、session、controller、UI 或 GUI 錯誤型別。這樣腳本能執行同一套 app 規則，不靠畫面狀態，也不必把 app 的私有政策推到下層。

已有 Qt-free contract 的 `gui.form`、`gui.form_adapter` 視同第二支；`gui.remote` 和 app 的 wire spec 則依 [ADR-0068](0068-remote-transport.md#分層與連線) 的〈分層與連線〉。例如 [Measure remote](../../lib/zcu_tools/gui/app/measure/remote/README.md#owners)使用 app 的 adapter 型別，移到下層會讓依賴反向。**依據。** 使用者 2026-12-12 裁定全 repo 長期採兩支規則，避免把只服務 app 的功能散到其他 package。三個 app core 與 Form 的 contract 見[可執行投影](#可執行投影)。

## 分層

依賴由高往低：組合根在使用者空間之上；lab 依賴框架；框架的 `gui`、`notebook`、`mcp` 位於 `experiment` 之上，`experiment` 使用能力模組。`apps` 和 `mcp_servers` 同層，不互相 import。具體的 `simulators` 使用 Program、Device 等框架接縫，不依賴 Experiment 或 GUI；框架不 import `simulators`。不要將執行入口變成共用函式庫；例如 `scripts/sync_data.py` 注入 checkout，傳輸實作歸 `utils.data_sync`。已用完就能刪除的離線轉換及舊格式對照一起放 `migrations/`，runtime 不留 shim 或 fallback。

框架測試不依賴實際 `zcu_lab`、`scripts`、實驗流程或預設值。用合成的 adapter 或 workflow 驗框架，用 ComponentDriver 驗框架 UI。Lab 定義以離線 probe 分別驗 run、save 和 analysis，不串 GUI e2e，也不把作者探查變成 durable 測試。見[框架測試的放置與依賴](../../tests/README.md#放置新增測試)、[UI 驗證](../../tests/gui-validation.md#ui-驗證)與 [experiment probe](../../lib/zcu_tools/experiment/README.md#offline-experiment-probe)。

**依據。** 使用者 2026-10-12 裁定框架測試可在沒有 lab 時成立，10-16 改用審閱 import 檢查，不搬目錄跑測試。10-14、10-19 分別裁定 migrations 可刪除、scripts 為獨立入口；10-25 採兩個同層組合根。10-30、11-01 裁定用離線 probe，分開驗 Run 與 analysis；12-06 將 Fluxdep spectrum 的離線轉換與入口一起歸 [migrations](../discussions/2026-12-06-fluxdep-spectrum-upgrade-owner.md)。

## 能力模組的兩類

`program`、`resources`、`device`、`qick_remote` 是有狀態能力，彼此不 import。它們依賴穩定的值型別與工具：`core`、`cfg_model`、`utils`、`analysis`、`simulate`、`plotting`、`datafile`、`progress_bar`。工具不反向依賴有狀態模組，工具之間也不可循環；工具只做自己擁有的 I/O，不自行讀外部資料補值。`simulate` 和 `datafile` 有更嚴格的封閉限制。常增功能的模組不該成為其他模組的依賴，否則它的改動會波及不需要這些功能的呼叫端。

### 共享核心 core 與 cfg_model

`core` 在 repo 只依賴 `utils`，處理無狀態格式和轉換；`cfg_model` 可用 `utils` 與 `core` 的 waveform、complex codec。型別至少由兩個有狀態能力模組使用，才為跨模組協作收進 `cfg_model`；不因此將單一模組的邏輯搬下去。Resources 實作 resolver、文件模型和檔案操作；Program 用 cfg 建執行型別，不反過來讓 persistent library 收納 native 執行物件。

**依據。** 使用者 2026-10-12 裁定 numpy scalar 的表示轉換歸 `core`，finite／strict JSON 的驗證留在 `datafile`、`resources` 各自邊界。使用者 2026-11-19 裁定波形候選只交取樣資料給 Program，不讓中間試播寫進永久資產庫，見[記憶體 arb 討論](../discussions/2026-11-20-in-memory-arb-waveforms.md)。Library header 的版號與逐筆 Spec 驗證見 [ModuleLibrary 的容器契約](../../lib/zcu_tools/resources/context/README.md#module-library)；Spec 與來源驗證的分界見 [ADR-0090〈資料表示與完整性〉](0090-working-document-validation.md#資料表示與完整性)。檔頭版號檢查見 [`format_version.py`](../../lib/zcu_tools/format_version.py)。

## 模組之間的合作

需要另一個模組尚未提供的能力，就擴充 owner 或停下來問。Caller 不重做對方的格式驗證、內部版面或回傳內容修補。兩個有狀態模組需要合作時，需求方定義最小 Protocol，由組合根注入外部決定的實作，或把組合放到上一層。框架自己提供的常用能力留內部子模組；為獨立使用而寫的 script 可以自帶算法。**依據。** 使用者 2026-10-20 指出注入本身也有維護成本，不為框架自有支援增加接線。

## 使用者空間的依賴原則

GUI、MCP 組合根和開發工具需要真實 lab 宣告時，只直接 import `zcu_lab.assembly`，不另複製一份定義。保留直接 Python import，不另建註冊或探索機制；Lab 在這個入口之後自行安排宣告與模組，框架不依內部檔名發現實驗。`migrations/` 可直接 import 舊資料所屬實驗與元件；做成多個 lab 共用的框架時改用 assembly。這不保證刪除 lab 後仍能啟動依賴該 lab 的組合根。

固定 optimizer benchmark 自備可閱讀的核心 pulse 序列與固定模型設定，不從 lab 取序列或讀可變 YAML，即使有一小段 pulse 序列因而重複。持續使用的模擬量測工具與測試不讀 `zcu_lab/simulation_envs/`；一次性研究可以讀已提交設定。手選完整 Run 的牆鐘工具不同：要量的是現行實驗及其 Form，由 assembly 取得實驗宣告，工具仍自持環境和資料場景。兩類量測不互相替代，見 [ADR-0096](0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e) 的〈模擬器的測試與量測分層，不做 e2e〉。

**依據。** 使用者 2026-11-12、14、15 裁定固定場景不受 lab 改動影響，並保留 assembly 與遷移的界線，見 [Lab 依賴討論](../discussions/2026-11-14-lab-dependency-boundary.md)。2026-11-22 要求量測工具自備設定。2026-11-23 裁定完整 Run 直接呼叫實驗定義，以免維護第二份實驗，見[手選場景牆鐘討論](../discussions/2026-11-23-curated-wall-time-scenes.md)。

### Lab 定義與組合根

Lab 透過 `zcu_lab.assembly.lab_definitions()` 交付宣告，不註冊或啟動宿主。每個框架入口擁有自己的窄 Protocol。所需欄位見 [`MeasureGuiLab`](../../lib/zcu_tools/gui/app/measure/lab.py)、[`FluxDepGuiLab`](../../lib/zcu_tools/gui/app/fluxdep/lab.py)、[`DispersiveGuiLab`](../../lib/zcu_tools/gui/app/dispersive/lab.py)及 [`MeasureMcpLab`](../../lib/zcu_tools/mcp/measure/lab.py)。組合根注入宣告，app 註冊並開啟資源。四個入口不需共享完整 `LabDefinitions`，否則不需要它們的入口也會依賴 Measure catalog 或 fluxdep 政策。組合根使用的完整宣告欄位見 [`LabDefinitions`](../../zcu_lab/assembly.py)；登錄步驟見 [Lab〈組裝與註冊〉](../../zcu_lab/README.md#lab-組裝與註冊)。Measure 啟動與交接見 [ADR-0064](0064-process-startup.md#measure-啟動腳本)。

組合根決定 log 位置；只有 Measure 另收資料根、startup 與 control port 選項。

查核工具由同次成功登錄取得宣告 Adapter 的來源，不用 `Adapter.run` 猜。路徑慣例偏差只警告。**依據。** 使用者 2026-10-28 採用各入口只依賴所需的宣告。來源交接由 designer 2026-11-25 代裁，使用者 2026-11-26 覆核保留同次交接，但改為警告，因為是維護慣例，不是使用門檻。見[來源為何隨成功登錄交付](../discussions/2026-11-24-registry-key-paths.md#後記來源隨成功登錄交付)、[路徑偏差的警告與來源資料異常的處置](../discussions/2026-11-26-registry-key-path-warning.md)與[檢查工具](../../tools/README.md#registry-key-paths)。

### 使用者元件與模擬環境的放置

Lab 自訂元件由 `zcu_lab.components` 明確註冊。Lab 的 `BuiltinComponent` 保持最小，wiring 與具體元件欄位留各自的 schema，見 [Lab components](../../zcu_lab/components/README.md)。實驗專用 helper 留在需要它的實驗；workflow 專用 helper 留該 workflow，多個 workflow 需要的才放 `zcu_lab/workflows/common/`。工作流程的專用步驟自行組取數與分析，可重用實驗的 Cfg、Result 與 RunSpec 作保存，不把另一個實驗的 run 或 analyze 當作這個步驟的 helper。若這一步本來就是要執行一個實驗，可經 [ADR-0062 的 `run_core` 轉接](0062-experiment-workflow.md#問題與決策)執行 core。

**依據。** 使用者 2026-10-16 裁定基礎元件以外各有獨立子模組，10-23 要 BuiltinComponent 保持最小。2026-11-01 將 workflow helper 放回 workflow，讓一起變動的程式碼在同一處，取代 [10-21 承載討論的後記](../discussions/2026-10-21-workflow-positioning-and-hosting.md#後記)所記的舊位置。自訂 startup、preset 和各自的 template 見 [ADR-0097](0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數) 的〈Python 是環境入口，preset 的 YAML 是參數〉與 [Lab policy〈Startup 腳本與 entry-template 各自獨立〉](../../zcu_lab/POLICY.md#11-startup-腳本與-entry-template-各自獨立)。

## 模擬器是封閉的子模塊，模型由使用方聲明

`simulate` 不 import 其他 `zcu_tools` package。它擁有 `simulate.boundary` 的共用型別與聲明模型的介面；只收物理參數的數值元件留在 `simulate`，具體裝置組合交使用方。框架只供機制和最小範例，不硬編模擬參數。具體環境放 `simulators`，板子 profile 由呼叫端提供。各環境與共用錄製的分工見 [Simulators〈Environment ownership〉](../../lib/zcu_tools/simulators/README.md#environment-ownership)。不把單一環境的[腔記憶](../../lib/zcu_tools/simulators/ftf/physics/README.md#cavity-drive-composition)或six 的路由後 scatter（屬於 [six 的路由與取數流程](../../lib/zcu_tools/simulators/six_fluxonium/environment/README.md#routing-and-acquisition)）變成共用環境的可選 hook。通用模擬測試和計時只需要模型介面；要量實際模型，由呼叫端提供場景，不讓通用計時核心 import 物理環境。

**依據。** 使用者 2026-11-01 裁定框架不硬編模擬參數，2026-11-15 裁定先維持封閉子模塊及模型注入，見[封閉子模塊討論](../discussions/2026-11-15-simulator-closed-submodule.md)。衰減模的數值與 Notebook 選模分工見 [coherence](../../lib/zcu_tools/simulate/fluxonium/coherence/README.md)與 [t1_curve](../../lib/zcu_tools/notebook/analysis/t1_curve/README.md)。PFB 的 Program 查詢和環境篩選見 [ADR-0094](0094-simulation-readout.md#adc-plan) 的〈ADC plan〉；漂移的設定及 truth log 見 [ADR-0097](0097-simulation-environment.md#每輪輸入) 的〈每輪輸入〉。獨立發佈仍是[草稿](draft/simulator-standalone-package.md#方向)，不是現行安裝契約。

### 真實 acquire 與模擬邊界

實機 acquire 不執行模擬。原生 QICK v2 `AveragerProgramV2` 和 `MyProgramV2` 都只經 `SimulationAcquireMixin` 接入模擬。拿掉 mixin，Program 不留模擬邏輯、參數或型別；docstring 可以說明模擬行為。Lab 不傳模擬專用參數給 Program；環境看編譯後的事件與自己的接線，不從脈衝名稱猜物理角色。`program-simulation-imports` 禁止 `program.v2.simulation` 以外的 Program 模組直接依賴模擬套件；`framework-no-simulators` 也禁止 mixin 依賴具體環境。Import 檢查不取代執行路徑審閱；仍須核對實機 acquire 不會呼叫模擬邏輯。

**依據。** 使用者 2026-10-26 要求真實 acquire 不走模擬；2026-11-23 追認將模擬專用估時與參數自 Program 入口移除，見[mixin 討論](../discussions/2026-11-23-program-simulation-mixin.md)。原生 QICK 與框架 Program 的共同接點見[原生 QICK 模擬邊界](../discussions/2026-12-04-native-qick-simulation-boundary.md)。

### 獨立模擬的組裝與清理

不經 Experiment 或 GUI 組裝環境，以及何時使用 `close()`，見 [ADR-0097](0097-simulation-environment.md#獨立模擬的組裝與清理) 的〈獨立模擬的組裝與清理〉與 [simulators README](../../lib/zcu_tools/simulators/README.md)。交給 GUI 後的資源 owner 見 [ADR-0064〈啟動腳本交付的資源歸 GUI〉](0064-process-startup.md#啟動腳本交付的資源歸-gui)。

## 實驗計算與 GUI 接線

實驗的 `core.py` 各自取數、分析與作圖，`gui.py` 解析來源、接線與決定寫回。不呼叫另一個實驗的 run 或 analyze，也不造假來源或用旗標隱藏不同取數。可重用數值放 `analysis`；認得 lab 型別的 helper 放家族內部或 `zcu_lab/v2/support`，不要從外家族取私有 helper。各 leaf 宣告自己用的 cfg 欄位，不繼承別的實驗，原有 validator 除另有裁定須保留。單一家族的序列產生與查表留家族內；改 owner 不留 re-export。圖的軸、標籤、線與點直接交 Matplotlib。共用層只提供一致、常見且複雜的繪圖工具，不為多個實驗組整張分析圖。公開 renderer 的使用見 [Lab v2 README](../../zcu_lab/v2/README.md)。

給 GUI 的分析摘要最多隨掃描點數或 shot 數成長到 O(log N)。完整數值留給計算或畫圖；GUI 不重跑擬合或另造摘要型別。Writeback 的有限值檢查與摘要整理不是分析。摘要大小的實際檢查見 [Measure 的摘要大小上限](../../lib/zcu_tools/gui/app/measure/README.md#immutable-definition-values)，作者分工見 [Lab GUI contracts](../../zcu_lab/v2/gui-contracts.md#ownership)。

**依據。** 使用者 2026-10-24 指出分析不屬於 GUI；10-30、11-02、11-12 裁定數值可共用，各實驗仍獨立取數與作圖，因為表面相似不代表兩個流程應一起改。11-02 限制 analysis 摘要規模，12-06 限制繪圖 helper 的範圍。

### 即時圖工具與機制

共用 module 的 `Plots`、FigureCollection 和 PlotHost 擁有呈現及 owner 更新，已顯示圖的變更經 `@plots.on_plot_thread`。Lab 的即時線圖、熱圖與 scatter helper 只修改指定 axes 的 artists，不承擔 refresh 或 Plots lifetime。**依據。** 使用者 2026-10-24、30 選框架持有更新機制、lab 可自行改格式，執行緒邊界用明確 decorator 避免隱藏。見 [plotting 更新](../../lib/zcu_tools/plotting/README.md#原生-matplotlib-更新)及 [Lab 即時圖工具](../../zcu_lab/v2/support/README.md#即時圖工具)。

### Two-tone 廣掃的選峰與窗口

數值選峰與窗口由 `analysis.fitting.spectrum.fit_spectrum` 負責；Lab 的 `twotone/freq` 決定明填選項、IQ 投影與作圖，不把 lab options 傳給數值工具。此 GUI 選峰政策不適用於 notebook fluxdep 或 workflow calibration。使用者 2026-11-16 要求廣掃可處理多個 transition，並選擇保留 model type 與 expected center 作為主要控制。依中心找局部峰可避免弱峰被廣掃裡的強峰掩蓋；這個選峰策略由 agent 決定。使用者 2026-11-18 過目並說明只作建議。原話見 Git `e827dbecc`、`1f4b16aa0`。門檻見 [Two-tone 設定](../../zcu_lab/v2/twotone/freq/guide.md#sequence-and-key-settings)，窗口見[頻譜判讀](../../zcu_lab/v2/twotone/freq/guide.md#read-the-figures)。

## Library key 與 module slot

**規則。** Library 自管容器，`cfg_model` 定義持久 Spec 的型別與驗證。條目用元件和名稱定址，例如 `Q1.pi_amp`。種類看條目自己的 `type` 或 `style`，不寫進 key。同一元件的 module 和 waveform 共用名稱；寫入時若同名條目屬於別的種類（pulse、readout、reset、gate、waveform）就拒絕，不覆寫。運算式只讀參數和 slot，要讀條目的欄位就經 slot 寫，例如 `$qubit.module.x180.gain`。

component 的 slot 只指下游要使用的 module，不為每套校準另設 slot。單音 readout 和 slot 都屬於 resonator，qubit 從綁定的 resonator 取得。Framework 不替 lab 累積校準結果或檢查齊全。

**否決的選項。**
- 保留 `Q1.pulses.pi_amp` 這種分組：分組重複條目的 `type`，寫 key 的人卻要自己選對；多一種 module 還可能要多一組並改一次存檔格式。
- 在 key 加固定的一段，例如 `Q1.lib.pi_amp`，或替參數欄位設保留字：只有運算式直接讀條目時才需要區分，而沒有人這樣寫。

**依據。** 使用者 2026-10-16 確認 slot 的分工，2026-10-25 裁定 readout 歸 resonator 且不遷移舊點，2026-12-24 裁定拿掉分組、舊 Run 的快照不轉換。同名條目屬於別的種類就拒絕寫入，是 designer 代裁，使用者 2026-12-24 追認。既有 entry 的升級與舊 Run 的處理見[存檔格式變更歷程](../storage-format-history/2026-12-24-library-names.md)。CZ 用一筆條目與 inline pulse 的裁定見 [CZ gate 討論](../discussions/2026-12-05-cz-gate-module.md)；欄位見 [cfg_model](../../lib/zcu_tools/cfg_model/README.md)。

## Mux group 是實驗室的 component 定義

Lab 用既有 ComponentRegistry 登記 Mux group，不新增 framework registry 或 wire schema。Group 擁有完整 readout 和有序 resonators，完整 tone 按原索引對應。Lab 解析 qubit／resonator 配對，Program 不解讀 group。Run 如何從完整清單選出讀出 tone，見 [ADR-0079〈固定具名元素與參與清單〉](0079-form-field-transitions.md#固定具名元素與參與清單)。寫回由 adapter 用固定的 Run／Load 來源決定，不從目前 alias 猜。**依據。** 使用者 2026-10-16、18 裁定專屬 group、scalar alias 與分開的有序 qubits／resonators；10-20 裁定一般實驗優先用 readout slot，但 onetone 與直接處理讀出的實驗除外。Wiring、時間與初值見 [Lab components](../../zcu_lab/components/README.md#wiring)及 [Mux readout 初值](../../zcu_lab/v2/mux/README.md#mux-readout-與表單初值)；完整 group 如何接到表單見 [Lab〈Mux 綁定驗證〉](../../zcu_lab/v2/support/measure/README.md#mux-綁定驗證)。

## 分析 app 的輸出與寫回

**規則。** Fluxdep 與 Dispersive 依路徑讀寫。輸出是獨立產物；不需開 entry，也不從 entry 推導檔名。只有選了既有 entry 及其中的 fluxonium，匯出才另外更新 global。若先開 entry 才能讀譜或匯出，外部光譜便無法獨立處理；若從 entry 推導路徑，只想換寫回目標也會改變輸出位置。

`gui.app.analysis_project.core` 驗證共用目標及元件 kind；兩個 app 的 core 分別擁有自己的匯出規則，供 GUI 與 Notebook 使用，不收 GUI state：路徑、fit 與選填的寫回目標已足以匯出。不為每個 app 各寫一套 kind 判斷，也不要求 lab 注入這項共用判斷。詳細接縫見 [Analysis project 的寫回目標](../../lib/zcu_tools/gui/app/analysis_project/README.md#選填的寫回目標)、[Fluxdep 的匯出器](../../lib/zcu_tools/gui/app/fluxdep/README.md#export_fluxdep_fit)與 [Dispersive 的匯出器](../../lib/zcu_tools/gui/app/dispersive/README.md#export_dispersive_fit)。

**邊界。** 寫回與輸出分開提交：先驗證兩份資料，再提交 global，最後原子替換輸出檔。不做跨檔 rollback；輸出 I/O 失敗不撤銷已提交的 global。匯出不呼叫 Database Save、不追加 ledger，也不以舊的 `params.json` 補值。分析 app 不接 Measure 的硬體或 tab owner。這不改變 [Measure 的 entry 與 predictor 選擇](0067-gui-application.md#獨立-predictor)。Fluxdep 分開處理 predictor frame 與 component period，見 [ADR-0082](0082-component-flux-frame.md#量測-writeback-與獨立分析匯出)；Dispersive 寫回用元件的 `ext`，避免過早加固定欄位。直接放在第一層，與其他 `ext` 值一致，不另加 dispersive 子表。只留輸出檔或移除 Entry／Qubit 欄都無法完成選填的 global 寫回。

`datafile.read_spectrum_source` 讀檔，`analysis.fluxdep.native` 把 native 或 Labber 資料投影成光譜，`plotting.fluxdep` 畫圖。App 的共用 [NativeSpectrumDialog](../../lib/zcu_tools/gui/app/analysis_project/README.md#nativespectrumdialog)以 caller 提供的候選與 snapshot 中的儀器名建立選單，不從 component 推導。掃描儀器的預選讀法由 lab 注入，因為只有 lab 知道實驗 cfg 的欄位和布局。`resources` 擁有 alias 語法及 [分析工作檔與結果格式](../../lib/zcu_tools/resources/README.md#分析工作檔)，不判斷元件 kind；舊格式的離線轉換歸 `migrations/`。

**依據。** 使用者 2026-10-20 設立共用分析 app owner，2026-10-23 選元件範圍，2026-12-12 將 native 讀取交給 `datafile`，2026-12-15 確認分析工作檔的 owner、手動匯出不因 fit 過期而拒絕，並裁定 Export 不記 ledger。使用者 2026-12-14 與 2026-12-16 裁定依路徑匯出，2026-12-16 裁定 Dispersive 寫回只用 `ext`。原始討論未入庫。

### 裝置快照與分析投影

`device` 解讀 snapshot 標量。Fluxdep 載入保留同次快照裡所有有限數值，不用 component 過濾；Dispersive 只向快照取換算所需的裝置。指名讀取與讀取全部是兩個入口，因為指名的非數值項要報錯，讀取全部時非數值項要略過。載入對話框只向 `device` 取有限數值項的名稱，不在預選時讀單位。App 不解讀 driver settings 或實驗 cfg。見 [Device 的 snapshot 讀取契約](../../lib/zcu_tools/device/README.md#實驗控制與-acquisition-snapshot)。

被掃儀器取掃描軸，不重加該儀器的快照值。Fluxdep 匯出、Dispersive 載入和切換 predictor 都只比對參與換算的單位。比對時，`native`、`a.u.` 與空白的單位標籤（如掃描軸標籤）視為未記錄，可與任何單位相容。兩個已記錄的單位不同就拒絕。這不放寬多儀器聯立求解的精確比對，也不做單位換算。見 [analysis 的單位契約](../../lib/zcu_tools/analysis/README.md#多-device-flux-座標)。Dispersive 把 predictor 中無觀察值的其他儀器當 0，不論整份或個別值缺失，並指名提示。掃描軸的儀器缺定義仍拒絕。若無快照就拒絕，多儀器 predictor 便無法配 Labber 譜；也不在 Load 時補填採集當時的值。Fluxdep 推導 frame 區分整份與單值缺失，見 [Fluxdep 的 frame 推導](../../lib/zcu_tools/analysis/fluxdep/flux_frame.md#推導-predictor-flux-frame)。

切換 Dispersive predictor 時，沿用已載入譜並用新參數重算 flux 軸。不得把新能量配舊 flux 軸擬合，也不要求使用者重讀原譜。參數相同只換路徑，不清結果。驗證及結果失效範圍見 [Dispersive〈Predictor〉](../../lib/zcu_tools/gui/app/dispersive/README.md#predictor)。

**依據。** 指名讀取由 advisor 於 2026-10-27 代裁，使用者未覆核（Git `257e8cc3a`）。使用者 2026-12-14 裁定 Fluxdep 讀取全部數值，2026-12-15 確認實作規格；2026-12-14 與 2026-12-16 裁定分析單位相容規則，2026-12-16 裁定 Dispersive 缺值與換 predictor 的處理。指名提示沿用這一題的提案。

## 開發工具的數值交接

凍結數值與獨立參考解如何交給量表、量測如何分時，見 [ADR-0096〈凍結數值輸入與參考解交接〉](0096-simulation-validation.md#凍結數值輸入與參考解交接)及[〈場景庫〉](0096-simulation-validation.md#場景庫)；固定場景對 lab 的限制見[使用者空間的依賴原則](#使用者空間的依賴原則)。

## 可執行投影

[`.importlinter`](../../.importlinter) 檢查依賴，審閱檢查責任是否放對位置。

| Contract | 擋住的依賴 |
| --- | --- |
| C8 `layers`、C9 `top-level-acyclic` | 低層指向高層、頂層 package 循環。 |
| C10 `stateful-independent`、C12 `tools-no-stateful` | 有狀態能力彼此匯入；穩定工具反向匯入有狀態能力。 |
| C11 `cfg-kernel-external-only`、C19 `core-utils-only` | 阻擋 `cfg_model` 和 `core` 匯入各自禁止清單上的模組，包含 `format_version`。C11 逐一列出 `cfg_model` 不可用的 `core` 子模組，新的 `core` 子模組不會自動納入。放置仍依[文字規則](#共享核心-core-與-cfg_model)審閱。 |
| C13 `mcp-remote-only` | MCP 依賴共用 transport 與各 app `remote` package 以外的 GUI 模組。`remote` 內只取 wire spec 的分工由審閱核對，見 [ADR-0068〈分層與連線〉](0068-remote-transport.md#分層與連線)。 |
| C14 `entry-definitions-composition-only`、C16 `framework-no-user` | Lib 匯入 lab 元件（C14）；C16 涵蓋整個 `zcu_lab`，含元件。 |
| C15 `user-core-no-gui`、`experiment-directories-independent` | Lab core 依賴 GUI；實驗匯入其他實驗或外家族 helper。 |
| C20 `runtime-no-migrations`、C21 `library-no-script-entrypoints` | 框架依賴遷移或使用者腳本入口。 |
| `composition-roots-above-framework-and-lab`、`lab-assembly-only` | 兩組合根互相依賴，或從 lab／框架反向依賴組合根；組合根和 tools 直接匯入 assembly 以外的 lab 子模組。 |
| `simulate-closed`、`datafile-standalone` | 各自匯入任何其他框架 package。 |
| `framework-no-simulators`、`simulator-environments-no-host` | 框架依賴具體環境；環境依賴 Experiment 或 GUI。 |
| `analysis-project-core-no-gui`、`fluxdep-core-no-gui`、`dispersive-core-no-gui` | App core 匯入 Qt、共用 GUI 機制或同 app 的其他模組。兩個分析匯出 core 可依賴 `gui.app.analysis_project.core`。 |
| `shared-no-analysis-project` | 共用 GUI、session、remote 或 Measure 匯入 `gui.app.analysis_project`。Workflow core 的前端限制另由 C18 `workflows-core-no-ui` 檢查。 |
| `form-core-no-ui-policy`、`form-adapter-no-host`、`form-editor-no-host` | Core 依賴 app、widgets、remote、experiment 或 Qt；生成器依賴 host；Editor 依賴 app、remote、experiment 或 MCP。 |

新增 lab 直接子模組時補進 `lab-assembly-only` 的禁止清單；新增框架頂層 package 時補進 `simulate-closed` 和 `datafile-standalone` 的禁止清單，維持兩者封閉。記為債務的 `ignore_imports` 只減不增，依確切 module 對註明是債務及由誰移除。明列的合法例外不是債務。例如 C10 尚容忍部分 `program.v2.modules` 依賴 `resources.context`；新程式應依賴 `cfg_model` 的契約，不仿照舊依賴。
