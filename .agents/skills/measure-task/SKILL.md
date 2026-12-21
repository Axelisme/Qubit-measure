---
name: measure-task
description: 量測或分析任務的推進與裁定。接到新任務、恢復既有任務，或結案沉澱經驗時使用。
---

# Measure task

**讀者：** agent。建立任務地圖，每輪用證據回答一個問題，據此裁定下一步。

`<repo>` 是任務的 repo cwd。`<task-dir>` 是 `<repo>/.agent_state/measurement-tasks/<task-id>/`；既有任務沿用已確認的位置。

## 1. 接收任務

依 [Map〈INDEX 模板〉](references/map.md#index-模板) 建立或更新地圖。確認目標、結果用途、有效 policy、求助及通知條件。追問會改變可行動作的缺口，沿用仍有效的授權，只推進不受缺口影響的工作。

預算涵蓋適用的時間、金錢與設備占用。成本未知時，記估算依據與限制投入的條件。跨夜或無人值守長跑須先取得涵蓋該投入的授權。

開始或恢復任務時，依 [Knowledge〈核對入口〉](references/knowledge.md#核對入口) 確認知識庫可讀，或記下初始化受阻的原因。輸入是既有資料、任務要裁定分析結果時，先讀 [Analysis〈地圖與輸入〉](references/analysis.md#地圖與輸入)；按該頁調整預算、證據及恢復檢查。

完成條件：地圖列出結果用途、有效 policy、預算與求助條件，每個必要缺項都有待答問題。

## 2. 建驗收階梯

把目標拆成使用者能接受的可觀察狀態，逐階寫所需證據。近期寫清楚，遠期保留條件分支。例如：找到 resonator 並以窄掃確認；以證據確定 qubit 頻率與分支；π 脈衝通過 AllXY；在工作點量到 T1／T2 且 fit 可信。

依循知識庫路線或文獻流程時，把每一步列進階梯。跳步時在 round 記理由與替代證據。

依 [Map〈INDEX 模板〉](references/map.md#index-模板) 把影響下一步的未知留在「霧」，用 frontier 指出能推進驗收的下一輪。

完成條件：每階都有可核對的接受狀態與所需證據，路線無未交代的跳步，frontier 指出近期問題及未解條件。

## 3. 開 round ticket

每輪依 [Round〈Round 模板〉](references/round.md#round-模板) 建 ticket。先定義問題，再比較候選的資訊價值與成本。按剩餘預算選擇，用模板記理由、預期觀察及其他結果如何影響選擇。成本估計附依據，未知要列出。按 [Measure MCP〈日常與細部操作〉](../../../lib/zcu_tools/mcp/measure/operations.md#日常與細部操作) 選入口。例行量測先選符合目標的 recipe；既有資料足以回答時先分析，不為取得分析入口重做量測。操作仍受有效 policy 與硬體授權約束。

模擬任務開始選動作前，先讀 [ADR-0097〈每輪輸入〉](../../../docs/adr/0097-simulation-environment.md#每輪輸入)，依該節區分量測證據與只限使用者明確 debug 授權的模型真值（包括 preset YAML 的模型參數及推導量）。

完成條件：round 已記一個問題、可行候選及成本、選擇理由與可辨別的預期觀察。

## 4. 執行並留下證據

操作 GUI、核對 live operation 或編輯作用中 point 的參數、library、aliases 前，讀 [Run measure GUI](../run-measure-gui/SKILL.md)，依該頁選入口並取得現況。離線分析依 [Analysis〈Round 與裁定〉](references/analysis.md#round-與裁定)。

可用原生檔案、搜尋與 Git 工具維護任務紀錄，並建立或執行離線分析腳本。Python 用 `uv run --directory <repo> --no-sync -- <command>`，沿用 repo 環境，不自行安裝依賴。一次性腳本與衍生輸出留在 `<task-dir>`，保留原始資料。

要改 recipe 流程時，把 `zcu_lab/recipes/` 的檔案複製到 `<task-dir>/recipes/`，改副本並用它的路徑執行 `recipe_run`。共用檔由使用者或 DEVELOPMENT agent 更新。Recipe 只經 `RecipeSession` 操作 GUI 與儀器。

舊 point、舊 library 或舊結果檔與現行程式不符時（讀取拒絕、版本較舊、slot 或欄位不認得、cfg 無法還原），先讀 [存檔格式變更歷程](../../../docs/storage-format-history/INDEX.md)，用檔中的格式識別或實驗名搜尋。

按 [Round〈持久化〉](references/round.md#持久化) 記錄輸入、操作和產物。執行 recipe 時記下檔案路徑；執行改寫的副本時，另記相對共用檔的改動。Point 檔案編輯須記路徑與 reload 回覆或 watcher 已安裝的 revision 證據；未驗證的磁碟候選列為待確認，不當作生效值。

完成條件：round 可追溯輸入、執行與產物，失敗或未知項目皆有已核對範圍與待確認事項。

## 5. 裁定結果

先依 [Knowledge〈查找與適用性〉](references/knowledge.md#查找與適用性) 取得與本輪問題相符的判讀方法。依 [Round〈Round 模板〉](references/round.md#round-模板) 核對圖像、條件與分析假設，再寫直接觀察和暫定物理圖像。

依 [Round〈裁定〉](references/round.md#裁定) 記接受、重做、改道或求助，以及各自的下一步。裁定後依 [Tab 生命週期〈使用者的 tab 與清理〉](../run-measure-gui/references/tab-strategy.md#使用者的-tab-與清理) 處理 tab。

完成條件：round 有觀察、物理圖像、知識依據、裁定與下一輪，接手者能看出已接受什麼及剩餘缺口；符合條件的 tab 已關，留下的已在 round 記理由。

## 6. 更新地圖或求助

用 round 證據更新地圖的驗收階梯、物理圖像、有效決策、霧、剩餘預算與 frontier。依 [Map〈地圖的邊界〉](references/map.md#地圖的邊界) 處理 policy 變更。

目標、policy、風險取捨或必要背景需使用者裁決時，列觀察、已試路線、選項與待答問題。使用者中斷或接手時，按 [Map〈恢復與交接〉](references/map.md#恢復與交接) 記錄暫停並重新核對現況。

完成條件：INDEX 指出下一輪，或明確標成暫停並指出等待的輸入；執行中操作與待確認結果都已列出。

## 7. 結案與沉澱

交付對照驗收階梯的結果、證據位置、適用條件與剩餘不確定性。未達標時交付進度、阻礙、已排除路線及下一個必要輸入。依 [Map〈Artifact 與保留〉](references/map.md#artifact-與保留) 交代 live operation，並依 [Tab 生命週期〈使用者的 tab 與清理〉](../run-measure-gui/references/tab-strategy.md#使用者的-tab-與清理) 完成清理。

出現新辨別方法、反例、適用限制或專家修正時，依 [Knowledge〈沉澱與 kind〉](references/knowledge.md#沉澱與-kind) 核對是否應沉澱，以及怎麼選 `route`、`judge` 或 `analysis`。

完成條件：交付可逐階對照驗收，未結操作均已交代；可重用經驗已提交知識庫，沒有則在結案 round 記明。

## 恢復任務

讀本頁後，按 [Map〈恢復與交接〉](references/map.md#恢復與交接) 找有效 policy 原文、核對現況與下一動作。按步驟 1 核對知識入口，從 frontier 接回步驟 3 至 6。

完成條件：有效授權、現況、失效觀察與下一動作都已核對；因使用者中斷而暫停的操作，只在取得新指示時恢復。
