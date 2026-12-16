---
date: 2026-11-22
status: active
superseded_by: null
related:
  - 2026-11-22-presentation-rules.md
  - 2026-11-22-amp-rabi-shot-moments.md
basis:
  repo:
    before_task: 85e48d392961e9d990797febc27b761ea4b30fca
    verified_candidate: 18214ab7cce221ee88bab411a83a67f48b7131c7
---

# GUI 與 MCP 共用 Analyze 摘要，analysis 算 shot SEM

## 結論

使用者 2026-11-22 將採集摘要限於 cfg 的 Reps×Rounds 和實驗已回傳的實際施加值。GUI 和 MCP 用 adapter 提供的同一份文字。一維資料的逐點誤差棒當時按是否在意數值大小選用 shot SEM；設計者代裁由 analysis 提供估計器，標題和圖例仍由各實驗 core 寫，使用者未另外覆核。[ADR-0092〈呈現規範〉](../adr/0092-experiment-figure-presentation.md#呈現規範)記現行分工。

## 為什麼不保存完整採集摘要

當時 RunMetadata 沒有完成輪數、提前停、實際 shot 數或施加值。Schedule 知道取數進度，但一個 Run 可有多次 acquire 和 retry，合併這些數字得另訂規則。只在 session 顯示不必改存檔，卻仍需新增 runtime 到 Analyze 的通道，重開也沒了。使用者不需要前三項，不為此擴大 RunMetadata。[ADR-0062〈Capability 與 driver limits〉](../adr/0062-experiment-workflow.md#capability-與-driver-limits)說明為什麼取數觀察留在取數日誌。

T2 Ramsey 已回傳實際 detune，原先卻沒有 GUI／MCP 共用的顯示入口，也沒有把它保存到 native 結果。重開只能列原 cfg 的 Reps×Rounds，不用 cfg 猜實際 detune。使用者把是否保存實際值留給各實驗。Adapter 直接提供顯示行，不用 Result summary 或 recipe payload 再編碼一份。

## 誤差棒回答的是點平均有多準

繪圖 helper 已能畫指定範圍，缺的是資料和算法。使用者選逐發樣本標準差除以保留 shot 數的平方根，估計點平均的不確定度。各輪平均之間的變異含漂移，不是同一個量。各實驗各算又會分歧在缺值和分母。只對當時已有計數或二階矩的實驗畫，會漏掉被點名、只保存平均的傳統 Rabi 和 T1 圖。只有平均值的實驗在家族修正時再增加所需統計，不由平均反推。首例見[同日 Amp Rabi 的保存取捨](2026-11-22-amp-rabi-shot-moments.md)。[Analysis 的逐點 shot SEM](../../lib/zcu_tools/analysis/README.md#逐點-shot-sem)有現行算法；[ADR-0085 的 RB 統計](../adr/0085-numerical-fitting-owners.md#rb-圖上的-seed-間標準差)是另一個量，擬合參數誤差也不是這種棒。

共用 formatter 能統一字樣，不能自己知道圖的物理量或分支。當時掃描 110 個 core，在 61 個 Live 路徑的同檔呼叫圖查不到明寫的 title／legend。這不等於畫面一定無標題，也沒有找到能先共用 formatter 的呼叫端。沿用 [ADR-0072 的實驗計算與 GUI 接線分工](../adr/0072-module-boundaries.md#實驗計算與-gui-接線)，不加 formatter 或新呈現契約。調查、審查和原問答未入庫。

## 後記

同日的[連線與頻譜裁決](2026-11-22-data-point-lines.md)擴大適用範圍，spectrum 有現成資料可估時也畫；數值和呈現的責任不變。
