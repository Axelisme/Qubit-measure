---
date: 2026-11-22
status: active
superseded_by: null
related:
  - ../../zcu_lab/v2/fastflux/distortion/freq/guide.md
  - ../adr/0085-numerical-fitting-owners.md
basis:
  repo_commit: a90cb66bbaa7e5269572d375fef321936dbeb3cc
  clean_baseline: d7efc0e694c63f6f1bc3639dd65338aa33d061bd
  external_sources: none
---

# Fast-flux 頻譜擬合失敗

## 結論

2026-11-22，designer 依使用者 2026-11-21 的常設授權保留 `fastflux/distortion/freq` 整次 Analyze 失敗的行為，也保留它作為頻率掃描的呈現驗收代表。代裁涵蓋本次驗收輸入與取證流程，不改產品行為或驗收門檻，也不給額外算力。使用者未另行覆核。一次成功取數仍可能沒有 Analyze 圖；掃描資料與 Live 圖照留。這次只補 [實驗指南的圖與失敗條件](../../zcu_lab/v2/fastflux/distortion/freq/guide.md#read-the-figures)，未更改取數、分析、存檔或預設值。

## 兩次失敗發生在哪裡

以 298 MHz 為模型先驗的[離線 FTF 模擬](../../zcu_lab/simulation_envs/FTF/README.md) Run 報 `NoValidKernel`，不能用來對照 Analyze。改用 599 MHz 先驗的另一組輸入在 26.83 s 取得 11×15 點，原生存檔重讀等值；其中一列有限 IQ 的 Lorentzian 擬合超過評估次數，公開 Analyze 約 31 s 後報 `AnalysisFailed`，沒有產圖。兩個頻率都是先驗，不是量到的共振。當時的診斷沒有定位失敗的等待列，也沒有確定擬合失敗的原因。

## 為什麼不改成部分成功

含 NaN 的列本來就略過；有資料且已經嘗試的擬合拋錯，則是另外一回事。共振參考由成功峰點估計，不是獨立真值。例如首列失敗時，跳過它會換掉用作錨的第一個峰點。若要發布部分結果，須另定如何標示失敗列，以及第一個參考點失敗或所有列都失敗時怎麼回覆。這個實驗持有等待列與參考估計；MUX 的 tone 可以隔離失敗，本案共用參考，不能直接套用。數值工具與實驗的通用分工另見 [ADR-0085 的實驗責任](../adr/0085-numerical-fitting-owners.md#實驗保留的責任)。

當時只確認超出評估上限，沒有證明加大上限、改初猜或刪列能修好數值問題。改拿相位實驗當代表則看不到頻率峰位，不能補本例的證據。因此當時不把改 fitter 或換代表併進呈現修正，也未用這次診斷改動呈現規範。

## 驗收還缺什麼

先在乾淨的 detached 基準 `d7efc0e69`，用公開介面 Load 舊 H5，再跑 Analyze，不重採也不改檔。這可分開查存檔相容與擬合失敗，但不能把在有未提交改動的版本上取得的 Live 圖升格為乾淨的前圖。若要重採前後圖，兩版用同一個經核對的輸入，讓掃頻蓋過預期共振，也留足等待時間取樣來讀 flux 暫態。[R0 的同源讀者包](../../zcu_lab/v2/figure-style.md#r0不讀程式碼也能判讀)是獨立的驗收條件。本例要用同一次有效 after Run 的證據，不能拿別次 Live 圖補。沒有合用輸入、核准或有效圖，就回報證據不足。額外算力另請核准，不自動重跑或降低門檻。

本批沒有做校準或新的前後對照採集，代表 R0 未驗收。見 [Families 部分交付與未驗代表](2026-11-22-families-partial-delivery.md)。上述 FTF 資料與診斷未入庫。本文沒有記乾淨基準的重播結果。
