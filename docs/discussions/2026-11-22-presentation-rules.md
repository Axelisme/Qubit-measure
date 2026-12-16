---
date: 2026-11-22
status: active
superseded_by: null
related:
  - ../adr/0092-experiment-figure-presentation.md#呈現規範
basis:
  repo:
    wave/presentation-rules-20261122/integration: 5832fe32321e68e7cde5b90a66528d32b8052a09
  external:
    - "Leon Ding, Novel Gates with Superconducting Fluxonium Qubits, MIT Physics PhD thesis, 2023"
---

# 實驗圖放判讀重點，採集資訊進摘要

## 結論

使用者 2026-11-22 選擇讓圖只放物理量、模型與判讀，由存檔路徑定位 Run，GUI 和 MCP 的 Analyze 摘要另列採集資料。當時只有對數值大小敏感的一維圖須畫逐點誤差棒，判峰位的 spectrum 和二維圖例外。這承接 11-20 的 R0–R9 和統一顯示單位；該版 `figure-style.md` 見 Git `5832fe323`。顯示改用同套詞彙（如 µs），不改保存的單位。[ADR-0092〈呈現規範〉](../adr/0092-experiment-figure-presentation.md#呈現規範)記現行摘要、來源與誤差棒分工。

## 讀者少了哪些資訊

R0 讀者懂物理、不看實作，只看表單、guide、Live、Analyze 圖與摘要。一份 joint readout 的表單寫 `1000×10`，圖只寫 `acquired_shots=8192`，讀者分不出是否同次取數；這不表示其中一個數錯了。只有擬合誤差也看不出單點不確定度。另有答卷看不懂品質值、欄位與單位，或無法算出下一步該改多少。[呈現指南的 R0 讀者檢查](../../zcu_lab/v2/figure-style.md#r0不讀程式碼也能判讀)有操作方式。

**採集資訊的位置。** 比較過只放圖頁尾、只放摘要、兩處都放。設計者起初建議兩處都放，好讓單張圖也能辨認來源。使用者認為圖名本來就能定位 Run，採摘要方案，因為取數設定不是圖上要判讀的物理重點。

**誤差棒的範圍。** 比較過能算就全畫、只強制機率／計數畫二項棒並標 shot 數、以及不訂規則。第一種會對不看逐點大小的圖補無用資料，缺逐輪資料或二階矩時還要為圖改取數；第二種漏掉傳統 Rabi、T1 等平均訊號雖非機率／計數，仍要判讀逐點大小的圖；第三種沒解決讀者無法評估單點的問題。使用者改用判讀目的分，不用資料型別分。

## 如何借用 Ding 的圖

使用者指定 Ding 的博士論文作版式參考，不要求重做論文實驗。設計者依讀者答卷補規則，審查時把下列做法限定在已有資料與框架能力內：

- 圖只用分析 owner 已回傳的 fit 品質及既有選取判定，不另算、不訂門檻。不能把平均 IQ 縮到 0–1 就叫機率，也不為改圖另做分類校準。序列示意有助判讀才放。
- 用現有 Result 或 Analyze options 標初態與分支，不替換位置名和元件名，也不為補標籤加跑。論文圖引用圖號、頁碼，並指出 observable、掃描量或準備態的差異。
- 表單改物理 label，不改 cfg key 或位置名；用同一單位詞彙，必要時一句話寫清楚怎麼填。Module 欄位可說脈衝角色，不保證顯示解析後的參數。是否新增顯示能力另查。
- Guide 用內容檢查表，不固定章序。寫物理假設、可辨識量和可量化的下一步，不寫板子限制；板卡排錯另見 [ADR-0075〈判讀依據放知識庫〉](../adr/0075-agent-interface-layers.md#判讀依據放知識庫)。Recipe 對應表單的輸入用同 label 和單位，控制欄說自己的作用；報告對齊同一個量的可見名稱，不另造摘要型別。

使用者 2026-11-23 追認 population、分支標籤、物理 label 與 Reset 消歧、欄位說明、以及論文比較五項。五項以外的補充不是使用者逐條裁定。現行呈現指南分列 [observable 與分支標籤](../../zcu_lab/v2/figure-style.md#r12y-軸畫物理-observable)、[Form label 與欄位說明](../../zcu_lab/v2/figure-style.md#f1label-用操作員的物理用語)，guide 則改採[固定章節](../../zcu_lab/v2/measure-authoring.md#operator-guide-格式)。原問答、讀者包與逐圖比對未入庫。

## 後記

11-22 稍後，[連線與 spectrum 討論](2026-11-22-data-point-lines.md)取消一維 spectrum 的 shot SEM 例外，二維圖仍不套用；[共用摘要討論](2026-11-22-shared-presentation-facts.md#結論)定下哪些採集資料列入摘要。各家族先用已有資料，不把未做的共用能力當成已交付。

11-23，[圖上事實與寫回建議](2026-11-23-inverted-error-bars-and-figure-facts.md#圖報數值writeback-報建議)撤回在原生圖上顯示既有選取判定的規則。

12-06，[來源提示](2026-12-06-measure-tab-source-tooltip.md)讓 GUI Run 身分另顯示在頂層實驗 tab 的 tooltip，不改採集摘要或 MCP。
