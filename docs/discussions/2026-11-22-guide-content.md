---
date: 2026-11-22
status: active
superseded_by: null
related:
  - 2026-11-21-form-board-limits.md
  - 2026-11-22-presentation-rules.md
  - ../adr/0075-agent-interface-layers.md#判讀依據放知識庫
  - ../../zcu_lab/v2/figure-style.md#operator-guide
  - ../../zcu_lab/v2/operator-workflow.md
basis:
  repo_commit: 91421a8d176b796718a4b37245b2bb61cb6cd383
  external_sources: none
---

# 實驗 guide 只寫操作者需要的內容

## 結論

2026-11-22，使用者選擇更新 guide 規則並按 family 一次清理 111 份。Guide 給懂物理、沒讀過實作的操作員，只保留完成量測與判讀所需的內容。約 40 行只供參考，不是門檻，也不能據此刪關鍵操作說明。現行寫法見 [Gd1–Gd3](../../zcu_lab/v2/figure-style.md#operator-guide)。

## 為什麼要清理現有 guide

使用者指出，guide 放了太多細節、特例和本該沉澱的知識。以 `91421a8d176b796718a4b37245b2bb61cb6cd383` 的 111 份 guide 盤點，行數中位數 55，最長 239。分層抽 20 份的 1,401 個非空行，量測、序列、物理、讀圖和下一步共 314 行，約 22.4%；Native、Labber 格式和舊檔行為占 24.6%，是最大單項。這是用來找重複，不用來判定哪些設定可刪。

只改規則最省，但操作員還是得在多數舊 guide 裡找需要的資訊，直到各實驗再次修改。讓 GUI guide pane 和 MCP `recipe_guide` 同時引介知識庫，可方便找排錯和判讀案例，卻要改兩個介面，且不是眼前 guide 太雜的解法。使用者選擇先清理，不改 GUI／MCP 顯示及傳遞；清理完再按實際查找需求決定是否加知識庫入口。

## 當時依什麼去重

只有操作員能從原處取得等價資訊才刪。表單、圖和摘要一起支援判讀，不用 guide 重抄介面。保留實驗獨有的前置校準、必要設定與理由，例如 T2 取樣窗口、shot SEM 的量義和 readout 等待起點。代表 guide 用表單、guide、Live、Analyze 一起做 [R0 讀者檢查](../../zcu_lab/v2/figure-style.md#r0不讀程式碼也能判讀)。

- 共用的 Open、Defaults、Refresh、Apply、Save 搬到[操作員共用流程](../../zcu_lab/v2/operator-workflow.md)；當時一般寫回門檻由結果或預覽說明，若交代不全，guide 仍留必要說明。11-23 的 [Gd2 寫回例外](../../zcu_lab/v2/figure-style.md#gd2先核對操作員能在哪裡看到同一資訊)改由 Writeback owner 補齊，不在 guide 重列門檻，也不把判定移進結果或圖。[當時圖與 Writeback 的分工裁定](2026-11-23-inverted-error-bars-and-figure-facts.md#圖報數值writeback-報建議)說明理由。
- 存檔和舊檔行為回存取介面或格式文件；recipe 留空行為回公開 schema，並核對何時失敗。
- 模擬器限制進 [FTF README](../../zcu_lab/simulation_envs/FTF/README.md)，驗收缺口留相應工作紀錄。板子限制、排錯與可重用判讀依 [ADR-0075〈判讀依據放知識庫〉](../adr/0075-agent-interface-layers.md#判讀依據放知識庫)處理；只供維護者的理由留負責行為的程式註解。

## 依據

這次與 Gd1–Gd3 同步調整了[程式 docstring 與 guide 的分工](../../zcu_lab/v2/experiment-authoring.md#3-docstring-說明量測序列與結果)、[如何寫 cfg 說明](../../zcu_lab/v2/experiment-style.md#3-寫法判斷)和 [Measure 的 guide 格式](../../zcu_lab/v2/measure-authoring.md#operator-guide-格式)。原始分層盤點未入庫。更早的讀者定位見[表單板子限制討論](2026-11-21-form-board-limits.md)，不看實作也要能判讀的理由見[呈現規範討論](2026-11-22-presentation-rules.md)。
