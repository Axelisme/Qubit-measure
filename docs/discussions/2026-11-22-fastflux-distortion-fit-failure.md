---
date: 2026-11-22
status: active
superseded_by: null
related:
  - ../../zcu_lab/v2/fastflux/distortion/freq/guide.md
  - ../adr/0085-numerical-fitting-owners.md
  - 2026-11-22-presentation-rules.md
basis:
  repo_commit: a90cb66bbaa7e5269572d375fef321936dbeb3cc
  clean_baseline: d7efc0e694c63f6f1bc3639dd65338aa33d061bd
  external_sources: none
---

# Fast-flux 頻譜擬合失敗

## 結論

2026-11-22，designer 依常設授權保留 `fastflux/distortion/freq` 整次 Analyze 失敗的行為，也保留它作為頻率掃描的呈現驗收代表。這不是使用者對新行為的裁定。一次成功取數仍可能沒有 Analyze 圖；掃描資料與 Live 圖照留。這次只補 [實驗指南的圖與失敗條件](../../zcu_lab/v2/fastflux/distortion/freq/guide.md#read-the-figures)，未更改取數、分析、存檔或預設值。

## 兩次失敗發生在哪裡

第一次輸入在 FTF 模擬的 Run 階段報 `NoValidKernel`，沒有留下可作 Analyze 對照的輸入。另一次量完 11×15 點，原生存檔重讀等值；其中一列有限 IQ 的 Lorentzian 擬合超過評估次數，公開 Analyze 報 `AnalysisFailed`，沒有產圖。後一次的 599 MHz 是模型先驗，不是量到的共振。當時的診斷沒有定位失敗的等待列，也沒有確定擬合失敗的原因。

## 為什麼不改成部分成功

含 NaN 的列本來就略過；有資料且已經嘗試的擬合拋錯，則是另外一回事。共振參考由成功峰點估計，不是獨立真值。若悄悄略過失敗列，連第一個參考峰點都可能改變。若要發布部分結果，須另外決定如何標示失敗列、何時參考不可估、全部失敗回傳什麼。[ADR-0085 的實驗層分工](../adr/0085-numerical-fitting-owners.md#實驗保留的責任)也說明為何不把 Mux 各 tone 的失敗隔離套到這些共用參考的等待列。

加大評估上限、改初猜或刪列都沒有根因證據。改拿相位實驗當代表則看不到頻率峰位，不能補本例的證據。這些都不屬於 [呈現規範](../../zcu_lab/v2/figure-style.md)的修正。

## 驗收還缺什麼

先在乾淨基準公開 Load 舊 H5，再跑 Analyze，不重採也不改檔。這可分開查存檔相容與擬合失敗，但不能把舊 run 的 Live 圖升格為乾淨的前圖。若要重採前後圖，兩版用同一個經核對的輸入，讓掃頻蓋過預期共振，也留足等待時間取樣來讀 flux 暫態。R0 是獨立的條件，要有同一次有效 Run 的設定、Live 圖、Analyze 圖和摘要，能讓沒看過實作的讀者判讀。沒有合用輸入、核准或有效圖，就回報證據不足，不自動重跑或降低門檻。

本批沒有做校準或新採集，代表 R0 未驗收。見 [Families 部分交付與未驗代表](2026-11-22-families-partial-delivery.md)。上述 FTF 資料與診斷未入庫。
