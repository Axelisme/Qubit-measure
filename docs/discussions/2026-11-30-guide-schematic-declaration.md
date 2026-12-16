---
date: 2026-11-30
status: active
superseded_by:
related:
  - ../adr/0067-gui-application.md
  - 2026-11-21-wall-time-coverage.md
  - 2026-11-26-registry-key-path-warning.md
  - ../../zcu_lab/v2/measure-authoring.md
basis:
  repo_commit: c9dc78f07
  external_sources: none
---

# Guide 示意圖以宣告指名

## 結論

2026-11-30，使用者選擇讓 adapter 指名 Guide 頁右側的示意圖，不讓 GUI 依檔名尋找。同一輪討論又裁定用一個 `Guide(markdown, schematic=None)` 指名正文檔與選填的圖檔。選 Guide 才看圖；不指定就沒有示意圖，讀圖失敗只警告，不阻止開 tab。當時選的原則是 GUI 要顯示的檔案由宣告指名；這次改的是 Guide 正文和右側示意圖，不是 Markdown 裡的行內圖。

## 為什麼指名，不自動找圖

使用者有時看不出實驗在做什麼，希望在實驗分頁加示意圖。Guide 的 Markdown 能內嵌圖片，但塞在左欄，右欄卻只有 `(no plot yet)`。把圖放到右側，比改 Run 的空白圖佔位簡單；後者還需要多管清圖與 Load 的狀態。

固定找 `schematic.png` 不需改介面，卻會讓同一目錄的不同 adapter 共用圖。從 `guide.gain.md` 推到 `guide.gain.png` 不必改註冊，也能分圖。混合方案可覆寫預設圖，但仍須知道宣告目錄。使用者否決的是混用發現與宣告，因為作者得記兩套找檔方式。

若全改成發現，連 guide 也要找。讀呼叫者 stack frame 會把宣告位置變成隱藏輸入，經 helper 建 adapter 時會靜默指錯目錄；從 Registry 推導則會讓[只供查核、不存入 Registry 的登錄來源](../../zcu_lab/README.md#lab-組裝與註冊)進入框架。如果靠目錄發現實驗，又會把路徑慣例變成硬規則。明列實驗保留固定順序，錯誤能定位到清單中的一行，也不妨礙 Reload experiments 重新匯入並執行 `register_all`。[舊牆鐘稽核設計](2026-11-21-wall-time-coverage.md#為什麼不猜-guide-檔名)也曾否決從 key 猜 guide 路徑，因為搬檔後容易不同步。

使用者同意缺圖時在右側顯示錯誤與路徑，條件是不加複雜判斷。既然讀圖失敗原本就要換成提示文字，直接附路徑即可。這次沒有改「宣告但缺 guide 正文」仍報錯的契約。

## 為什麼合成 `Guide`

先把 `schematic` 加成獨立參數，`Adapter.__init__` 從六個參數變七個，超過 PLR0913 的 `max-args = 6`。幅度最小的改法是加一行 `noqa`，但後續每加一種說明就繼續加參數。把上限改成七則會放寬整個 repo 的檢查，不合[不新增容忍項的規則](../code-quality.md#既有容忍項先嘗試修除理由留在原地)。使用者選擇把同給操作員閱讀的正文和圖放在一起，未來有摘要、圖說或多圖需求時再擴 `Guide`，不用擴 Adapter。代價是一次改 116 處宣告和十處測試，不留舊寫法。

## 依據與範圍

以 `c9dc78f07` 為基準，原始對話未入庫。[ADR-0067 的 Adapter 宣告邊界](../adr/0067-gui-application.md#adapter-capability-與事件)、[作者指南的正文和資源目錄說明](../../zcu_lab/v2/measure-authoring.md#operator-guide-格式)及[示意圖的宣告與讀取規則](../../zcu_lab/v2/measure-authoring.md#form-與固定來源)說明現行契約。這次不替任何實驗加示意圖，由各實驗作者按上列指南補圖。MCP 不回傳圖檔路徑；agent 有需要再裁定。
