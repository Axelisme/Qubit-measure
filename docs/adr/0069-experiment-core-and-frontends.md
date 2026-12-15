---
status: accepted
---

# 0069 — 實驗核心與前端的執行契約

## 核心與前端

**規則。** 實驗 core 用無跨次可變狀態的 class。作者以 typed cfg 和單次 `RunContext` 呼叫 `Experiment.run`，直接取得實驗自己的 Result。取得資料所需的選項與環境無關的預設值屬於 cfg，表單文字、expression 和來源選擇屬於前端。GUI adapter 與共用 `NotebookAdapter` 各自使用 core，不互相包裝。呼叫端建立具體實驗，不要求零參數 constructor，也不用為每個同步實驗另寫一層扁平參數入口。

**依據。** 使用者 2026-10-24 裁定實驗基底只留宣告，存讀交給外部函式；使用者 2026-10-31 裁定前端以黑箱呼叫 core。前端不必知道各實驗用了哪個 Schedule、buffer 或 Result 格式，實驗也不用照某個前端的呼叫習慣設計。改寫成函式或改用宣告式 definition 都不能代替這個責任分界。

**規則。** Core 正常返回的 Result 交給前端，發布與終局是前端的責任。Core 拋出的錯誤不轉成另一筆 RunRecord，也不取代上一筆成功 record。是否攔截錯誤、用什麼 buffer、如何組成部分結果，由作者在 core 內決定。停止訊號請作者盡快結束並返回，不告訴前端結果缺了什麼。GUI 的單次 Run 不因 Stop 來自哪個 scope 而改寫終局；發布及必需的後續步驟由 [ADR-0066〈取消與互動〉的 Run 終局](0066-operation-lifecycle.md#取消與互動)規定。

**依據。** 使用者 2026-10-31 裁定 core 是黑箱；使用者 2026-11-01 裁定 Stop 不把 GUI 的正常回傳改成取消。Workflow 如何組合一次 operation 的能力及轉接 core 介面，見 [ADR-0062](0062-experiment-workflow.md#問題與決策)〈問題與決策〉。Scope 的停止出口見 [ADR-0095](0095-workflow-recipe-cooperation.md#顯式-scope-與取消出口)〈顯式 Scope 與取消出口〉。

執行端在 Run 邊界固定具名 driver 綁定並建立新的 context、繪圖能力和停止作用域。Core 只借用 driver，不接管連線或 registry，也不往 cfg 或 record 放硬體 handle。若作者提供批次 setup helper，須先從 Run 的固定綁定確認該批所需名稱，再開始設定。這不是宿主的逐台預查，也不查全域 manager；何時 setup 由 core 決定。單次取數的 buffer 和 cache 歸當次 Run。Load、Analyze 和 Save 不要求連線。Schedule 和 Program acquire 如何傳遞 Stop、處理重試和在取數內早停，見 [experiment runtime〈Stop 與 Retry〉](../../lib/zcu_tools/experiment/v2/runtime/README.md#stop-與-retry)，不由 `TimelineBuilder` 接停止訊號。

[Experiment README〈實驗介面與資料〉](../../lib/zcu_tools/experiment/README.md#實驗介面與資料)說明 RunContext 和 records 的責任、裝置綁定與 Run 開始時的取樣。[Notebook README〈共用實驗入口〉](../../lib/zcu_tools/notebook/README.md#共用實驗入口)說明綁定與預設來源；[Notebook 包裝的責任邊界](../../lib/zcu_tools/notebook/README.md#共用責任與目前邊界)說明 cfg／options 的隔離。

### 實驗與 Run 不解析模擬來源

**規則。** Experiment 與 Run 包裝層只用一般 SoC、板子設定與裝置介面，不讀模擬 binding，也不以模擬身分選擇取數或存檔路徑。新 Run 不寫 `simulation_id`，不加替代欄位，不改舊 Run。

**依據。** 使用者 2026-12-04 裁定，見[同一取數和保存路徑為何不需要 `simulation_id`](../discussions/2026-12-04-native-qick-simulation-boundary.md)。模擬判定由 [Program 與 SoC 的接縫](0072-module-boundaries.md#真實-acquire-與模擬邊界)負責；要查啟動方安裝的環境，讀 [GUI 的來源日誌](0067-gui-application.md#soc-連線與模擬來源)。

## 身分、定位與顯示

### 綁定身分留在 adapter

**規則。** 實驗若需要把角色綁定成位置，GUI adapter 以同次固定 capture 解出身分，將位置換成 cfg 所需的數值，例如 Two-qubit 的 tone 索引。不要求其他實驗採用這種 cfg。Run metadata 保留來源，寫回時由 adapter 核對來源元件名與順序。圖需要元件名時，由實驗的 analyze options 收顯示標籤；adapter 從同次 capture 提供預設。Core、量測 cfg 與表單不另存 alias 的角色綁定；CZ Gate 自身的有序元件名仍是 gate 資料。分析不查角色，標籤也不是寫回身分。Notebook 使用者明填位置、校準與標籤，不另做角色推論。

**依據。** 使用者 2026-11-20 裁定，見[身分、位置與顯示的比較](../discussions/2026-11-22-two-qubit-identity-and-neutral-positions.md)。使用者 2026-12-12 裁定移除 Notebook 的角色推論：沒有呼叫端，保留它仍要同步 alias 的種類比對與名稱檢查。

### 只驗實驗所需的能力

**規則。** 不因範例樣品而限制元件的物理子種類。需要驗證某種物理種類時，先指出序列或分析依賴的能力，再由實驗的 Form 推導拒絕不相容的種類。這不放寬 [mux group 的有序拓撲契約](0072-module-boundaries.md#mux-group-是實驗室的-component-定義)。Two-qubit 的 Form 建構先核對 capture 的元件順序與已綁 readout，轉成 cfg 後再由該家族的 Form 核對同一次 capture 所要求的完整 tone 數。Tone 數相同不代表物理順序正確，仍由操作員核對。

**依據。** 使用者 2026-11-21 裁定並覆核共用規則，見[身分與中性位置](../discussions/2026-11-22-two-qubit-identity-and-neutral-positions.md)。兩次檢查由 designer 2026-11-22 代裁，使用者 2026-11-23 覆核；[覆核前的檢查設計](../discussions/2026-11-22-two-qubit-mux-binding-checks.md)說明為何不能只查一次。各實驗的接線細節見 [Two-qubit guide 的 readout 與角色接線](../../zcu_lab/v2/two_qubit/guide.md#bind-qubit-positions-and-readout-tones)。

### 同一位置不跨層翻譯

**規則。** 同一位置從 alias、recipe、cfg、表單到預設顯示沿用同一位置名，衍生欄位也沿用它。Two-qubit 採用既有 `qubit1`、`qubit2`，不另維護名稱對照。操作員可以把圖例換成實際元件名，不改位置或綁定。舊 point 依[操作指南重綁](../../zcu_lab/v2/two_qubit/guide.md#rebind-an-old-point)，不留舊名 alias。

**依據。** 使用者 2026-11-21 覆核代裁，見[身分與中性位置](../discussions/2026-11-22-two-qubit-identity-and-neutral-positions.md)。這沿用 [ADR-0079〈Remote 與 recipe〉](0079-form-field-transitions.md#remote-與-recipe)不額外翻譯位置的理由。

## Notebook 中斷與部分結果

**規則。** 主執行緒 Run 第一次 SIGINT 由 Notebook adapter 請求合作停止並計時，超時或實際再收到 SIGINT 才拋出 `KeyboardInterrupt`。Core 在期限內正常回傳仍按一般發布條件處理；拋出的中斷不發布新 record，也不交給 Schedule 合成部分結果。Stop 紀錄只表示送過請求，不判定結果完整性。

**依據。** 使用者 2026-10-31 裁定計時及預設十秒。裁定所針對的 Notebook 只送一次 SIGINT，後續按中斷只會在未及時結束時得到警告，不能依賴第二次訊號。秒數驗證與 handler 還原見 [`NotebookAdapter`](../../lib/zcu_tools/notebook/adapter.py)。

## Experiment tag 與 adapter

**規則。** 實驗用 `AXES_SPEC.tag` 宣告持久身分，GUI adapter 從同一 spec 轉接。框架只讀 adapter 的公開 tag，不取得具體實驗類，也不從泛型推回類別。

**依據。** 使用者於 2026-10-16 確認沿用；原裁定日期本文沒有記。經 adapter 存取可讓框架不依賴實驗類別。Tag 如何參與保存和還原見 [ADR-0063](0063-persistence-ownership.md#歷史-load-與-cfg-版本)〈歷史 Load 與 cfg 版本〉。

## 顯式 cfg 與裝置環境

**規則。** Notebook 使用 `CfgEnv(ml, device_manager)` 借用固定 library snapshot 與 caller 的 DeviceManager。顯式呼叫 `make_cfg(raw_cfg, CfgModel, env, overrides=...)` 以該 library 的 validation context 組裝 typed cfg，不讀取或設定 devices。參數值由 caller 在建立 raw cfg dict 時直接讀 point 或 roles，不交給 CfgEnv 解析 expression 或延遲求值。組裝失敗直接報錯，不 refresh 來源或退回舊 cfg。

CfgEnv 與 RunContext 分工不同。前者可跨次組裝重用；後者只有單次執行能力，不讓核心取得 point、library 或 registry 管理權。Run 不重新組裝 cfg、不重連、不補裝置。需要新的參數或 library 資訊時，caller 明確讀取來源、重建 CfgEnv，再次呼叫 make_cfg。

**依據。** 分開組裝與執行，core 才不需要管理工作文件或查全域裝置。[Notebook 的共用實驗入口](../../lib/zcu_tools/notebook/README.md#共用實驗入口)說明 Run 的 typed cfg 與裝置接縫。Registry 身分與關閉責任見 [ADR-0076](0076-device-activity-and-readback.md#單名稱-registry)〈單名稱 registry〉；模擬組裝與暖機移見 [ADR-0097](0097-simulation-environment.md#顯式-cfg-與裝置環境)〈顯式 cfg 與裝置環境〉。

## 相關規則

- 保存及舊檔載入見 [ADR-0063](0063-persistence-ownership.md#歷史-load-與-cfg-版本)〈歷史 Load 與 cfg 版本〉；實驗不靠掃描或 import 副作用發現，見 [ADR-0072〈Lab 定義與組合根〉](0072-module-boundaries.md#lab-定義與組合根)的 catalog 注入。
- GUI 模擬 worker 的選擇見 [ADR-0097](0097-simulation-environment.md#gui-simulation-workers)〈GUI simulation workers〉。

### 首發等待屬於 Program

首發等待的預設、零等待和 cfg 邊界移見 [ADR-0083](0083-program-macros-and-timelines.md#首發等待屬於-program)〈首發等待屬於 Program〉。

### Native 可選變數與 Labber 投影

可選變數何時省略見 [Experiment README〈實驗介面與資料〉](../../lib/zcu_tools/experiment/README.md#實驗介面與資料)；Native 與 Labber 的投影選集見 [ADR-0063〈歷史 Load 與 cfg 版本〉](0063-persistence-ownership.md#歷史-load-與-cfg-版本)。

### Cfg 欄位改名與 schema 版本

改名、刪除、共用純顯示欄位及值域擴張的版號規則移見 [ADR-0063](0063-persistence-ownership.md#歷史-load-與-cfg-版本)〈歷史 Load 與 cfg 版本〉。

#### 只有模擬測試資料時的舊結果格式

舊 layout 的載入例外移見 [ADR-0063](0063-persistence-ownership.md#歷史-load-與-cfg-版本)〈歷史 Load 與 cfg 版本〉。

### 圖形產物與呈現

繪圖能力、具名 Figure 與呈現生命週期移見 [ADR-0092〈圖形產物與呈現〉](0092-experiment-figure-presentation.md#圖形產物與呈現)。

### 三種分析生命週期

同步、Post 與互動成果的發布時點移見 [ADR-0092〈三種分析生命週期〉](0092-experiment-figure-presentation.md#三種分析生命週期)。

### 呈現規範

圖、摘要與寫回的責任分界移見 [ADR-0092〈呈現規範〉](0092-experiment-figure-presentation.md#呈現規範)。

#### 能推導的誤差棒都畫

適用圖型、同批資料與不可估的處置移見 [ADR-0092〈能推導的誤差棒都畫〉](0092-experiment-figure-presentation.md#能推導的誤差棒都畫)。

#### 圖以固定存檔幾何排版

Figure 排版與畫面縮放的分工移見 [ADR-0092〈圖以固定存檔幾何排版〉](0092-experiment-figure-presentation.md#圖以固定存檔幾何排版)。

#### 平均 IQ 的投影慣例

圖的預設轉換與例外移見 [ADR-0092〈平均 IQ 的投影慣例〉](0092-experiment-figure-presentation.md#平均-iq-的投影慣例)。

### 報告只寫本次做了什麼

未做校正及失敗原因的回報規則移見 [ADR-0092〈報告只寫本次做了什麼〉](0092-experiment-figure-presentation.md#報告只寫本次做了什麼)。
