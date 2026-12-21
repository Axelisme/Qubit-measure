---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../../zcu_lab/v2/figure-style.md#r4尺度跟著資料走
  - ../../zcu_lab/v2/figure-style.md#r10圖放理論重點採集設定放摘要
  - ../../zcu_lab/v2/two_qubit/conditional_phase/guide.md
  - ../../zcu_lab/v2/two_qubit/conditional_phase_heralded/guide.md#read-the-figures
  - ../../zcu_lab/v2/two_qubit/local_z/guide.md
basis:
  repo_commit: 84905b20391af1c65cee6db4b3a8242cc6248886
  external_sources: none
---

# Conditional phase 與 Local Z 的圖照推導順序

## 結論

2026-11-23，使用者選擇把普通及 heralded Conditional phase 的主圖排成 Bloch 向量、累積相位、條件相位三格。Local Z 一併改，用兩格並列兩顆 qubit 的向量與累積相位。診斷另放；取數、擬合、交點判斷、寫回和存檔不改。

使用者 2026-12-20 裁定取代兩版 Conditional phase 的圖，不再畫 Bloch 向量和診斷圖。現在上半畫各 CZ 次數的條件相位減 180° × 次數。下半原本改畫每個 CZ 的條件相位和三次曲線，2026-12-21 使用者再裁定換成各條線離 180° 的均方根距離，取距離最小的頻率，不再擬合斜率或曲線。離共振遠時布居漏到 coupler，曲線會折返，三次曲線因此偏掉，距離不受影響。相位怎麼由 X、Y 算出改寫在[指南](../../zcu_lab/v2/two_qubit/conditional_phase/guide.md#how-x-and-y-become-a-phase)。

同一裁定也取代兩版 Local Z 的圖。現在 Run 和 Analyze 各一張累積相位圖，不畫向量、contrast 或殘差。推導改寫在 [Local Z 指南](../../zcu_lab/v2/two_qubit/local_z/guide.md#how-x-and-y-become-a-correction)。

## 從觀測量推到 π 交點

使用者看不懂 heralded Conditional phase 的 Analyze 與 Live，也看不懂 Local Z，選重排時要求先解釋實驗原理。舊 Analyze 把 π 交點放在 ±180° 的接縫，另圖分列的兩條斜率還得自行相減。Herald 熱圖固定 0–1，Live 只畫 X/Y。只修視窗、改畫斜率差和縮色階，可以看交點，但向量、累積相位與斜率仍分在不同圖，看不出條件相位如何從投影算來。

Conditional phase 先準備 spectator 為 g 或 e，將 target 旋到赤道，施加 `n` 個 CZ，再用獨立 shots 量 X 與 Y。對各投影取 `σ = P(e) − P(g)`，用 `atan2(σY, σX)` 讀方位角。截距吸收固定的相位偏移；斜率是每個 CZ 的相位，兩種 spectator 的斜率相減才是條件相位。要能分辨斜率，CZ 次數差值的最大公因數要是 1；[頻率與 CZ 次數設定](../../zcu_lab/v2/two_qubit/conditional_phase/guide.md#prepare-the-form)說明現行分析要避開哪些次數。當時只量 1、3、5 會有半圈混疊。

因此前兩格選同一實測頻率：先標各 `n` 的向量，再畫兩種準備各自的相位直線。第三格畫 `θe − θg` 隨頻率的變化，把 180° 放在 0–360° 視窗中央，當時要標 π 交點及依既有規則能否提案。現行[普通版的交點與提案條件](../../zcu_lab/v2/two_qubit/conditional_phase/guide.md#when-no-frequency-is-given)和 [heralded 版的缺類檢查](../../zcu_lab/v2/two_qubit/conditional_phase_heralded/guide.md#read-the-figures)另有說明；[現行的圖與 Writeback 分工](2026-11-23-inverted-error-bars-and-figure-facts.md#圖報數值writeback-報建議)不讓圖轉述預選門檻。當時 heralded 版保留 gg、ee 以減少熱布居混合；ee 對調 spectator 標籤、反轉 `σ` 後共擬斜率，但各組有自己的 contrast 與截距。前兩格那時用 gg 的觀測和截距，第三格用聯合斜率差。[後來的合併顯示](2026-11-23-heralded-pooled-display.md)接替了前兩格的取法。

Local Z 讓另一顆 qubit 保持名目 g，兩顆輪流當 target。沿用 Conditional phase 的 Bloch 向量與累積相位畫法，左格用單位圓比較向量隨 `n` 旋轉，右格疊兩條累積相位線，列斜率、fit SE 和斜率取負得到的 correction。操作員不用再從分開的標題找兩個 correction。

X/Y、contrast、reduced χ²、herald 分布、殘差及 heralded 的 gg-only 結果各留在相應的診斷圖，herald 熱圖色階採資料範圍。這沿用 [R10 的物理重點](../../zcu_lab/v2/figure-style.md#r10圖放理論重點採集設定放摘要)和 [R4 的尺度](../../zcu_lab/v2/figure-style.md#r4尺度跟著資料走)。當時以 Ding 博論的物理觀測量呈現為參考，不照搬別的實驗的座標或圖格。

## 留下的問題

Designer 在驗收時釐清 Live 出點的節奏，不把改排程列入驗收。Conditional phase 以 CZ 次數為外圈，各 train 掃完整頻軸。Live 只畫資料齊全的頻率點，可能到最後一個 train 才同批出現；要靠曲線中途早停或擴窗，得另改排程。Local Z Live 隨完成的 `n` 更新累積相位。向量長度 `hypot(X, Y)` 的 [shot SEM](2026-11-23-phase-contrast-sem.md) 另案補上。

## 依據

改版依據是 `84905b203`；原始物理解說未入庫。現行讀圖見[普通 Conditional phase](../../zcu_lab/v2/two_qubit/conditional_phase/guide.md#read-the-figures)、[heralded Conditional phase](../../zcu_lab/v2/two_qubit/conditional_phase_heralded/guide.md#read-the-figures)和 [Local Z](../../zcu_lab/v2/two_qubit/local_z/guide.md#read-the-figures)。
