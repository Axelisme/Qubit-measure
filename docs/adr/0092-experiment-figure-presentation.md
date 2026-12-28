---
status: accepted
---

# 0092 — 實驗圖形與結果的前端呈現

## Experiment figure area

**規則。** Measure 的實驗 tab 將右側的 Figures、Data 與 Guide 交給一個具體 child widget。Child 不接收整個 tab、Controller 或 State，以具名型別的 callback 取得 root 的圖。兩邊不跨 owner 讀私有狀態，root 不保留搬走的控件別名。Root 仍負責表單、動作、訂閱與 State 投影；Run、Analyze、Load、admission、保存與終局仍由原 owner 處理。這項控件拆分不改公開行為、時序、同步例外、外觀、設定、主窗關閉流程或依賴。

**依據。** 2026-10-19 的 Qt 控件分工將切圖、預覽與 canvas 清理留在同一 owner，不增加抽象層。這項實作未記使用者裁定。見 [Measure UI 的 figure area 和 Data reader](../../lib/zcu_tools/gui/app/measure/ui/README.md)；變更見 Git `02386e6f1`、`ed2afce81`。

## Results browser 唯讀檢視

**規則。** Results browser 是由 Measure 開啟的獨立視窗。它與 `results.list` 唯讀索引 `Database/<entry>/runs/` 的原生結果，身分、角色和開始時間只取自 `data.h5` 的 metadata。只存圖或分析的 run 仍可瀏覽，缺少的身分或時間留空，不以 ledger 或現行 catalog 補齊。清單的 Entry 與 run 目錄名提供檔案位置，不是歷史身分，也不當作 Run ID。這是唯讀檢視入口，不要求歷史 cfg 符合目前 schema。按 Open 才由現行 catalog 解析 adapter，將索引確認的確切 `data.h5` 交給既有 Load admission；不改 Save、直接 Load 或它們的驗證，也不授權 GUI 探測 adapter 的 live cfg 或 Result。依賴沿用 `.importlinter` C8，frontend 依賴 experiment 再依賴能力模組，以及 C9，頂層 package 不互相形成循環。

**依據。** 使用者 2026-10-23 選獨立視窗以取得足夠空間，2026-10-24 裁定檔案仍可在原實驗已刪除或 cfg 已過時時瀏覽。原始討論未入庫，見 Git `2bc9107ea`。使用者 2026-12-15 裁定移除 ledger fallback，索引也不再綁定 `result`。Ledger 仍可供人直接讀檔，見 [ADR-0091](0091-records-ledger.md#ledger-只作紀錄)〈Ledger 只作紀錄〉。不為僅有圖或分析的 run 另寫身分，以免為瀏覽改長期保存格式。RPC 欄位見 [Measure remote〈Saved results〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#saved-results)。

**規則。** 瀏覽器首次開窗在背景索引，RPC 不借用瀏覽器的索引。掃描不是 operation，不單獨觸發關窗確認。索引固定 Database 實體根，允許目錄連結，不能隨改指變更讀取來源。固定目錄不代表凍結檔案，也不允許越過索引的讀取範圍。

**依據。** 使用者 2026-11-18 裁定背景索引，避免首次開窗等掃完，又不必維護跨次啟動的快取；2026-11-19 覆核掃描不算 operation 的關窗邊界。使用者 2026-12-02 裁定索引不因連結改指而換來源；可以接受資料不完整。Windows junction 是適用的目錄連結，Windows 實機驗證留給使用者。見[開窗與背景索引](../discussions/2026-11-18-results-browser-open-speed.md)及[當初的雙根方案及仍適用的改指保護](../discussions/2026-12-02-results-browser-linked-data-roots.md)。[Measure〈Results index〉](../../lib/zcu_tools/gui/app/measure/results.md#results-index)說明逐 entry 交付、拒用舊索引和未讀到 metadata 時怎麼呈現；[Results details](../../lib/zcu_tools/gui/app/measure/ui/results_details.py)說明如何分開顯示已存摘要與 parameters。

## 繪圖與限制

**規則。** Qt presentation 透過明確的 host 使用原生 Figure，不註冊自訂 pyplot routing。Worker 把 live 更新交給 host owner，不能任意修改 active artists；draw lock 不替代所有權。Queued signal 不凍結 Result，app 仍負責資料所有權及讀寫時機。GUI 不依賴 lab 的線圖、熱圖或 scatter 格式。

**依據。** Explicit host 讓排程和畫布的 owner 在呼叫點可知，不必用全域 backend 攔截建圖。移除 routing 見 Git `69bce6e5b`，live 更新接縫見 Git `8ba70ea3b`。[GUI plotting](../../lib/zcu_tools/gui/plotting/README.md) 說明 Qt canvas 與 thread-safety 的限制；[Plots 的更新入口](../../lib/zcu_tools/plotting/README.md#原生-matplotlib-更新)說明資料如何交給 owner。

### 呈現規範

**規則。** 操作員懂物理，但不必讀實作才能從表單、guide、liveplot 和分析圖理解實驗與判讀結果。圖放物理量、模型和判讀所需的事實。圖列核心或分析已回傳的品質值，不另算，可標估計失敗，不替操作員判定是否該寫回。Adapter 將預選與理由放在 Writeback review。Analyze 的採集摘要由 GUI 和 MCP 共用。Run 或載入的歷史來源在實驗 tab 的 tooltip 顯示，不必先 Analyze，也不借目前 Entry／Point 補資料。

**依據。** 使用者 2026-11-20 裁定 R0–R9，2026-11-22 裁定共用摘要，2026-11-23 裁定圖上事實與建議分開，2026-12-06 裁定把已提交來源放在 tab 的 tooltip。見[當初的呈現取捨，頻譜例外見後記](../discussions/2026-11-22-presentation-rules.md)、[共用摘要](../discussions/2026-11-22-shared-presentation-facts.md)、[事實與建議](../discussions/2026-11-23-inverted-error-bars-and-figure-facts.md)與[來源 tooltip](../discussions/2026-12-06-measure-tab-source-tooltip.md)。[實驗呈現指南](../../zcu_lab/v2/figure-style.md)寫單位、線型、文字與圖例等編寫細則；其中一維連續掃描在沒有擬合曲線時才連量測點，見[量測點何時連線](../discussions/2026-11-22-data-point-lines.md)。顯示不改保存單位。

#### 能推導的誤差棒都畫

**規則。** 一維逐點資料，包括一維頻譜，畫同批取數可估的標準誤；能用同批變異一階傳遞也畫。Live 有可用統計量就畫，便於判斷是否早停。只存平均的實驗在家族修正時新增二階矩，但不移除原先欄位；只有平均的舊檔仍照原契約讀取，不補算棒。One-tone 窄掃與 [TwoTone Gain Amp Rabi](../storage-format-history/2026-12-29-gain-amp-rabi.md) 是例外：兩者改存總和，舊平均檔離線讀取。Gain Amp Rabi 的例外也涵蓋校準 workflow；一般 Load 不讀其舊 Native，Labber 仍輸出一條由總和推導的平均 IQ 曲線。擬合參數用當次擬合的共變異，不以輪間散布代替點平均標準誤。IQ 散點和二維圖不套逐點棒，score 不當成逐發平均。必要統計量缺失或估計非有限就只去掉相應的棒，不借其他批次填補。讀出校正後的同一維資料，圖與 fit 使用同一個未截斷估計；傳遞抽樣誤差時視校正矩陣為已知。

**依據。** 使用者 2026-12-27 裁定窄掃從同一份總和還原平均與協方差，不另存平均。使用者 2026-11-22 選點平均的 shot SEM，並以全面套用取消一維頻譜的例外。使用者 2026-11-23 裁定納入可推導的一階誤差傳遞；先用已有統計量，不為補反演棒改取數或持久化。見[連線與頻譜](../discussions/2026-11-22-data-point-lines.md)、[一維反演量](../discussions/2026-11-23-inverted-error-bars-and-figure-facts.md)、[第一層誤差棒的代裁細節](../discussions/2026-11-23-errorbars-tier1-saved-stats.md)及 [MIST live 的誤差棒](../discussions/2026-11-23-mist-trace-propagated-sem.md)。估計器在 [analysis〈逐點 shot SEM〉](../../lib/zcu_tools/analysis/README.md#逐點-shot-sem)，跨 seed 的 RB 標準差是另一個量，見 [ADR-0085](0085-numerical-fitting-owners.md#rb-圖上的-seed-間標準差)〈RB 圖上的 seed 間標準差〉。

#### 圖以固定存檔幾何排版

**規則。** Measure 的 Run、Analysis、Post-analysis、Workflow 和 Data 沿用存檔 Figure 的排版。前端等比縮放整張圖並留白，不依圖磚形狀重排。Data 閱讀面和傳給 agent 的圖也一樣，agent 看到的版面就是存檔的版面，只是像素較少。圖作者按[呈現指南 R7](../../zcu_lab/v2/figure-style.md#r7在固定存檔幾何檢查版面)在存檔 PNG 驗版面；前端驗完整嵌入，互動畫布另驗資料座標。

**依據。** 使用者 2026-11-23 裁定。接受字隨整張圖縮放，換取同一 Figure 不因畫面形狀而換版面。見[圖磚沿用存檔幾何](../discussions/2026-11-23-figure-fixed-geometry.md)。使用者 2026-12-22 裁定傳給 agent 的圖沿用同一排版；先前另用較小的畫布，字會互相遮住，agent 讀到的版面與存檔不同。

#### 平均 IQ 的投影慣例

**規則。** 一維平均 IQ 預設投影到帶正負號的主軸。二維 flux／頻率圖沿頻率軸逐 bias 扣 IQ 背景再取幅值。另用幅值、相位、I 或 Q 時，在程式旁說明理由。這不改取數或已保存的 IQ。

**依據。** 使用者 2026-11-23 裁定同類圖沿用同一轉換，除非量本身有不同意義。見[平均 IQ 投影的比較和例外](../discussions/2026-11-23-mean-iq-plot-projection.md)。

### 報告只寫本次做了什麼

**規則。** Analyze 摘要和 recipe report 只報本次做過的處理，沒做的欄位留 null。異常寫 warning log；合法缺席不記成異常。只有程式讀者需要區分缺席和失敗等原因時，才加具名狀態。不以 identity matrix、空 dict 或非有限 JSON 數字代替 null。

**依據。** 使用者 2026-11-23 裁定，見[無校正的 Raman／STIRAP 摘要邊界](../discussions/2026-11-23-classified-raman-stirap-analysis.md)與[奇異矩陣的處置](../discussions/2026-11-23-singular-matrix-as-absent.md)。[Recipe README〈讀出調參〉的 Raman／STIRAP 回報](../../zcu_lab/recipes/README.md#讀出調參)說明欄位如何區分分類和校正結果。

## 圖形產物與呈現

**規則。** 作者用明確的 operation `Plots` 建立或接管具名 Figure，直接操作原生 Matplotlib。停止呈現不等於不建圖：無畫面的 host 仍讓作者建、更新和保存圖。前端持有 canvas 與選圖狀態；保存使用原生圖，不依賴 Qt widget。操作中的 Plots、完成後的具名圖集合、呈現資源各自有不同使用期。圖已登記不表示操作已成功。接管第三方 Figure 不能撤回已發生的顯示，也不隔離任意 pyplot 的全域狀態。

**依據。** 明確的 host 讓同一段實驗可以在不同前端執行，不必引入 ambient routing。數值 Analysis 不含 Figure，便於將同一分析交給不同呼叫端。代價是前端要將來源、數值、圖成組發布。見 [Plots 的具名 Figure、finish 與 release](../../lib/zcu_tools/plotting/README.md)；是否發布成功由 [ADR-0066 的 Run 終局](0066-operation-lifecycle.md#取消與互動)決定。

Workflow 的每次 operation 呼叫有自己的 Plots，與 workflow 圖共用 host，由 workflow 層管理兩組圖的使用期及投影名稱。此分工依 2026-10-22 的 operation 繪圖裁定；[Workflow README〈Ask 與顯示〉](../../lib/zcu_tools/experiment/workflows/README.md#ask-與顯示)寫公開名稱、finish／release 時點，以及作者如何重畫需保存的圖。保存不要求替 `Completed` 加圖欄位或再包一層 Result。

## 三種分析生命週期

**規則。** 同步分析接收明確 RunRecord 和實驗自己的 typed options，Notebook 成功後發布 AnalysisRecord。Post 接受採用的 primary、其來源及校準，不重跑 primary，也不讀尚未重新分析的表單；替換成功的 primary 才清除舊 post。Primary 和 Post 各自有圖與寫回提案。Notebook 的互動工具不在 core 實作 analyze，自己管 session，通過 Done 的驗證及收尾才發布，取消或失敗不取代上次成功。

**依據。** 同步、Post、互動需要的來源和完成訊號不同，不用同一個同步方法包住互動 session。見 [Notebook 共用實驗入口](../../lib/zcu_tools/notebook/README.md#共用實驗入口)的預設來源及歷史分析、[Measure 的 pane commit](../../lib/zcu_tools/gui/app/measure/services/pane_commit.py)與 [Measure writeback 的 Primary／Post proposals](../../lib/zcu_tools/gui/app/measure/writeback/README.md#complete-module-proposals)。T1、Singleshot GE 與 OneTone FluxDep 分別使用這三種形狀。實驗基底的 optional 方法不要求空實作，見 [`Experiment`](../../lib/zcu_tools/experiment/base.py)。

## 七項政策

| 政策 | 分工與理由 |
| --- | --- |
| G1 一般圖與 liveplot | GUI 在 Plots 收尾時呈現尚未顯示的一般圖，live 圖執行中就呈現。呈現不表示操作已成功。作者不寫前端分支；圖的更新接縫見[繪圖與限制](#繪圖與限制)。 |
| G2 圖形生命週期 | 停止 producer、最後刷新與 release 分開。Release 不銷毀使用者保留的原生 Figure，操作員還能重畫或存檔。見 [Plots 的完成與保留](../../lib/zcu_tools/plotting/README.md#完成與保留)。 |
| G3 名稱與接管 | 一個操作內一名一圖，不從另一個仍存活的 owner 偷移 canvas。另一 host 可呈現已 release 的 Figure，這不等於把它登記為另一操作的產物。另一操作需要新產物時，從資料重畫。[Plots 的具名 Figure](../../lib/zcu_tools/plotting/README.md#具名-figure)說明重複登記與接管。 |
| G4 多圖保存 | 保存處理選定的整組分析圖，不依目前選圖；截圖才看選圖。保存逐檔檢查輸出路徑，不預檢整批路徑，也不提供跨檔交易。保存結果對應產物身分，不表示圖形內容的版本；報告替換見 [Measure artifacts〈保存狀態〉](../../lib/zcu_tools/gui/app/measure/artifacts/README.md#保存狀態)。命名與重存見 [ADR-0063〈Run 輸出位置與 writer 權責〉](0063-persistence-ownership.md#run-輸出位置與-writer-權責)；保存用的固定輸出配置見 [Measure artifacts〈輸出規劃〉](../../lib/zcu_tools/gui/app/measure/artifacts/README.md#輸出規劃)。 |
| G5 晚到結果 | Notebook 允許先啟動、後完成的成功結果取代目前分析，操作順序由使用者負責；來源、實際 options、數值與圖仍成組。GUI 的 tab 在分析結束前拒絕另一次分析、Run 與 Load，見 [AnalyzeService](../../lib/zcu_tools/gui/app/measure/services/analyze.py)，完成的成果必屬於目前工作。 |
| G6 Notebook 互動前端 | Notebook 工具擁有自己的呈現和 session。見 [Notebook 的 FluxDepAnalyzer 入口](../../lib/zcu_tools/notebook/README.md#工作家族)，包括何時發布 Done 及何時保留舊成果。 |
| G7 GUI adapters | GUI 保存實驗定義的 typed 成功輸出、來源與圖。實驗決定要交付哪些重現資訊；框架不反查隱含依賴，不拿終態 options 改寫表單輸入，也不以反射支援兩種分析協議。作者介面見 [分析輸出與 Form cfg](../../zcu_lab/v2/gui-contracts.md#分析輸出與-form-cfg)。 |

**依據。** G4 的路徑檢查與保存結果以現行程式為準；使用者 2026-12-15 裁定，未找到既有使用者裁定時，以現行程式校正文檔。G4 原來的成功紀錄與 G5 的 Notebook 發布順序由 agent 選擇。使用者 2026-11-18 過目，明確只作建議，不是裁定。
