**讀者：** framework-dev、lab-author、agent。核對框架 UI、離線實驗、Form 快照與 Analyze 接線。

# GUI 與實驗定義驗收

[測試暫存目錄](../docs/workspace.md#暫存檔生命週期)用來保存 probe、截圖和比較結果。

## UI 驗證

框架 UI 改動走下列元件情境；實驗定義包含 live plot 或分析畫面時走離線 probe，不要求 ComponentDriver 走查。同時改兩側就各做一次。存檔 PNG 的版面看[圖形指南 R7](../zcu_lab/v2/figure-style.md#r7在固定存檔幾何檢查版面)；前端嵌入和指標座標依 [ADR-0092〈圖以固定存檔幾何排版〉](../docs/adr/0092-experiment-figure-presentation.md#圖以固定存檔幾何排版)分開驗。

### 框架 UI

1. 在 owning module 的 `tests/` 用合成 adapter 建情境。長期測試依[測試分工](README.md#測試分工)每個操作留一案，其餘走查情境不必留下。啟動與 teardown 可用公開 fixture；操作與判定只經 [`ComponentDriver` 的公開操作與快照](gui/_user_input/driver.py)，直接呼叫 Controller／`MainWindow` 指令的 smoke 不算。
2. 依使用者可見文字或既有 objectName 操作，送真鍵盤／滑鼠事件。不繞過 disabled、hidden 或全被 scroll viewport 裁掉的元件；可見區域依 Qt，不偵測其他 OS 視窗遮蔽。下拉選項 tooltip 要先開選單，再用 `hover_option` 在可見選項停留，不選取。
3. 判定具名可見狀態，如底部 status、元件可用性、tooltip、對話框、欄位值、圖例、軸標及可見曲線數。不讀 Controller、state store、私有屬性或結果資料。圖磚可比較 Figure 邏輯大小與成像像素邊界，包含 Data 縮圖及 `View figure`；曲線觀察只讀公開 Matplotlib artist 的可見狀態。背景完成用 [Qt owner-loop 等待](gui-lifecycle.md#qt-owner-loop-等待)。
4. 依[走查截圖](#走查截圖)決定要不要截圖。回報驗證結果（`review-done`）時留下重跑命令，有截圖就附路徑與判讀。使用者走查外觀及操作手感，不代替行為驗證。

#### 走查截圖

**規則。** 改動讓畫面看起來不一樣時，每個改到的畫面狀態截一張，存到 task scratch 並親自看過。看控制項有沒有擠壓、重疊或截斷，顏色與標記分不分得出來，圖的標題、圖例與軸標有沒有互相蓋住。只改行為就不截圖。例如把 Reset 按鈕移到別處，截移動後的那一頁；只改 Reset 還原哪些參數，就不截。

走查時暫時在情境裡加一行 `ComponentDriver.screenshot`，看完就刪。沒料到會變的畫面若跑版，這個做法可能看不到。

**依據。** 使用者 2026-12-30 裁定。這取代 2026-10-16 [每步親自看截圖](../docs/discussions/2026-10-16-agent-ui-e2e.md)的做法。每步存圖會留下大量幾乎相同的圖，也讓截圖呼叫跟著情境寫進長期測試。

### 實驗定義

1. 在 task scratch 寫 probe，import 受影響 Experiment 與它的 Cfg／Result 型別。用型別化物件填完整 cfg 及分析 options，不從 GUI Form 組 cfg 或手寫 JSON cfg。先過 Pyright、Ruff 再執行。依 [Lab 離線驗收](../zcu_lab/README.md#實驗定義的離線驗收)準備腳本與命令，按 [probe API](../lib/zcu_tools/experiment/README.md#offline-experiment-probe)建環境和處理失敗清理。
2. Run、存檔映射、分析分別選 `run_stage`、`save_stage`、`analysis_stage`。改到哪一階就驗哪一階，不必串完整流程。記錄 cfg、Result、options、環境接線、seed、精確命令、exit status、階段輸出；失敗保留原 traceback，不把殘留檔案當成功證據。
3. 核對 run record 的 shape／dtype。存檔通常要 `roundtrip_equal is True`，另判讀 `cfg_issue`。已知不存的 run-only 欄位先記原 record 的差異，再用副本驗其餘欄位；[probe 的 `compare_roundtrip`](../lib/zcu_tools/experiment/probe/_comparison.py)定義怎麼比。分析要判讀實際輸出，fit 後段拋錯則[查看同一 `Plots` 的殘留圖](../zcu_lab/README.md#準備-python-檔)。
4. 保存該階段的每張 PNG，逐張開啟並記錄路徑、預期和實際判讀。核對曲線或熱圖、軸標、單位、圖例和改動涉及的外觀。預期有圖卻沒有就記驗收缺口；檔案存在或數值通過都不等於看圖。[R7](../zcu_lab/v2/figure-style.md#r7在固定存檔幾何檢查版面)界定 Agg PNG 能驗的範圍。
5. 若也改到 Form、adapter 或預設值，做[快照比較](#實驗定義的快照比較)，交付時附逐條判讀。改到 Analyze 選項、摘要行或寫回提案，做[接線核對](#analyze-gui-接線的核對)。新增實驗另依[新實驗檢查清單](../zcu_lab/v2/experiment-authoring.md#寫新-experiment-時的檢查清單)開 GUI 給提出需求的人看過再交付。

Probe 驗 core 與存檔，不經 adapter 或 GUI lifecycle。`analysis_stage` 直接呼叫 `Experiment.analyze`，不驗 GUI [capability](../zcu_lab/v2/gui-contracts.md#capability-宣告與實作)或 [lifecycle hooks](../zcu_lab/v2/gui-contracts.md#共用-lifecycle-hooks)如何建立 Analyze options、發布摘要，也不建 writeback draft。離線通過不代表實機校準、物理模型，或 [R0 讀者包](../zcu_lab/v2/figure-style.md#組讀者包)已驗收；需要同次 Run 的證據不能用不同 Run 的圖及摘要拼接。框架 stage 測試用最小合成實驗，不逐家族驗 fitting 回復真值。

### 實驗定義的快照比較

**規則。** 改到 Form、adapter 或預設值時比較 base 和 candidate 的 [Entry 快照](../tools/snapshots.md#entry-快照)。範圍是所有註冊入口的 Form 欄位樹、preview 及 cfg，不含編譯程式、包絡與寫回提案。實作者逐條判讀變更是否預期，land review 對 target branch 再比。快照和判讀留在 task scratch，不入庫或進 gate；改預設值不用維護 pytest 期待值。快照工具本身以合成 adapter 驗框架；Run、Save、Analyze 按[實驗定義](#實驗定義)選 stage。

**依據。** 使用者 2026-12-05 裁定。見[快照為何比較兩次輸出及 CZ gate 重播](../docs/discussions/2026-12-05-entry-snapshot.md)。

### Analyze GUI 接線的核對

**規則。** 改到實驗 adapter 提供給 GUI 的 Analyze 或 PostAnalyze 選項、摘要行或寫回提案時，在 task scratch 用合成的 Run 與分析結果直接呼叫 [adapter 的公開方法](../zcu_lab/v2/measure-authoring.md#readout-分析與-writeback)。合成資料要走到這次改的分支。核對選項的預設、摘要文字，以及每筆提案的目標、數值、誤差、`selected` 與 `note`，不執行 Apply。

Probe 直接呼叫 core 的分析，快照只比 Form、preview 與 cfg，兩者都看不到這段。例如讀出鏈 T1 的標準誤大於 T1 時，若仍預先勾選 T1 與樣本紀錄，兩種驗收仍會通過。

**依據。** 使用者 2026-12-16 裁定，適用全 repo 的實驗定義。
