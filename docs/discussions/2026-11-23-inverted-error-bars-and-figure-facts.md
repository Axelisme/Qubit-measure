---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0092-experiment-figure-presentation.md#呈現規範
  - ../../zcu_lab/v2/figure-style.md#r11一維資料的逐點誤差棒
  - ../../zcu_lab/v2/figure-style.md#r3b結果旁寫-fit-品質
  - 2026-11-22-presentation-rules.md
  - 2026-11-22-shared-presentation-facts.md
  - 2026-11-22-fastflux-distortion-fit-failure.md
basis:
  repo_commit: c15a15706e064009c9f620be92ac6f2948fe6806
  external_sources: none
---

# 一維反演量的誤差棒與圖上事實

## 結論

2026-11-23，使用者裁定有同批 shot 共變異可傳遞的一維反演量也要畫誤差棒。一維讀出校正的圖與 fit 都用不截斷的估計，矩陣視為已知。同日撤回「在圖上轉述既有門檻判定」；圖可以報品質或估計失敗，是否預選寫回及理由留在 Writeback。

## 點和棒要描述同一估計

舊 circle 校正把布居截在 0–1，棒卻來自截斷前的線性反演。原估計若為 `−0.004 ± 0.006`，只把點移到 0，圖就不再表示那個估計。也不採用保留截斷再刪端點附近的棒，那裡正需要看抽樣誤差。改用未截斷的點，靠近邊界的點也會影響 T1 等 fit。二維 map 不改。

普通與 heralded Conditional phase、Local Z 已有可傳到相位的 X/Y 計數變異，當時卻沒畫棒；Raman 的兩個一維掃描與 STIRAP delay 本來就沒截斷，當時核對其棒。讀出校正只存矩陣，不存估矩陣的校正 counts；視矩陣為已知，就能用當次 counts 算棒而不改存檔。

Designer 不以寫回的矩陣條件數門檻遮數值。高條件數未必算不出點或棒，較長的棒本身就有資訊。只在標準誤不有限時略棒並記 log；wrapped phase 的棒在 ±180° 軸邊截斷，不繞到對側。連校正點也算不出來則[另有只發布分類圖的舊代裁](2026-11-23-singular-readout-analysis.md)，後由[視同無矩陣的分析與寫回](2026-11-23-singular-matrix-as-absent.md)取代。[ADR-0092 的逐點 SEM 契約](../adr/0092-experiment-figure-presentation.md#能推導的誤差棒都畫)收錄現行邊界。

## 圖報數值，Writeback 報建議

[舊呈現規範的判定選項](2026-11-22-presentation-rules.md#如何借用-ding-的圖)容許圖轉述既有判定。T2 Echo 的文件示例把 R²、殘差與相對誤差連同門檻放在圖上，當時沒有實作這張圖；Mux Ramsey 的驗收也曾因圖沒說明某 tone 為何未預選而退回。照舊就要讓繪圖取得寫回判定。

使用者撤回這個要求。圖可列擬合值、SE、R²、正規化殘差 RMS、參數相對誤差或沒算出值的事實。[Fast-flux 擬合失敗](2026-11-22-fastflux-distortion-fit-failure.md)是沒得到估計的例子，該案整次 Analyze 不發布新圖。若 `not identifiable` 只是某個已知指標沒過門檻，改個說法仍是判定。既有 Writeback review note 已能講為何沒預選，不必為此新增與繪圖之間的接線。品質值仍由分析回傳，繪圖不重算。見 [ADR-0092〈呈現規範〉](../adr/0092-experiment-figure-presentation.md#呈現規範)。

## 當時未涵蓋

Readout gain／QND 的同一張診斷圖上，只有部分估計量有足夠的抽樣共變異，當時未單獨替那些量加棒。T1 cov 的成對讀出積、R–π 的跨 lag 乘積和部分 readout gain 二階矩，沒保存可估其抽樣共變異的統計量。Fast-flux 相位及由它導出的 detuning 只存各格的平均 IQ。先讓各 guide 說明，若要補棒再決定取數資料。

## 依據

原始問答與 caller 盤點未入庫。使用者的兩次裁定都在 2026-11-23；估計器延續[摘要與逐點誤差棒的分工](2026-11-22-shared-presentation-facts.md)。
