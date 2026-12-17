---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0092-experiment-figure-presentation.md#能推導的誤差棒都畫
  - ../../zcu_lab/v2/figure-style.md#r11一維資料的逐點誤差棒
  - 2026-11-23-inverted-error-bars-and-figure-facts.md
basis:
  repo_commit: 3beb30d615620410a42f14003b3f9e3ddf13737b
  external_sources: none
---

# 已存統計量的第一層誤差棒

## 結論

2026-11-23，使用者選擇第一批只用已存統計量加誤差棒。Designer 依此範圍選圖，不改取數、存檔、擬合或 Writeback；舊檔仍按原方式讀取，有限點缺可估的 SEM 只省略該棒。

## 為什麼分批

盤點依資料成本分四層：讀已有統計量、加存 reducer sums、改用 summed 取數、保留 fit covariance。第一層的統計量已隨 Result 保存，重載後也可算，不必改取數或格式。一次做四層會把這些改動綁在一起。以 Gaussian 或 Wishart 近似補 SNR、Fsep、QND 等協方差指標的棒，也先不做，因為還要決定是否接受分布假設。

Designer 選了 reset bath length 和 readout power R1 的 Live／Analyze contrast；reset flux gain／length 只改 Analyze 的 ratio、residual 與選定點；當時 `chain` 的 `amp_rabi`、`len_rabi`、`t1`、`t2echo`、`t2ramsey` 只改 Analyze 的 joint residual。CycleSums 保存的是每批 pooled covariance，所以上圖量測點畫同樣長度的 pooled SEM，不是各點獨立估計。下圖 residual 已用 SEM 作單位，±1 帶是同一尺度。

審查指出，跨輪累加的矩沒保留各輪均值。棒包含投影雜訊，輪間均值變動也會併入散布，不能用它分開估計或扣除漂移。Designer 只更正說法，不改算法。

## 依據與限制

當時的盤點未入庫。這批遵循 [ADR-0092 的同批 shot SEM 規則](../adr/0092-experiment-figure-presentation.md#能推導的誤差棒都畫)和[把可推導的一維反演量納入誤差棒的裁定](2026-11-23-inverted-error-bars-and-figure-facts.md)。使用者指出 Live 的棒有助早停；本批 Live 圖用當次已取得、原本就會隨 Result 保存的統計量，不從存檔讀取。[MIST 另案改了取數與保存](2026-11-23-mist-trace-propagated-sem.md)。第二至四層另案，逐點 chain covariance 或拆分輪內、輪間散布也要另訂保存統計量。
