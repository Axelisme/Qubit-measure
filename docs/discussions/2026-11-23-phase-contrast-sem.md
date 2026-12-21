---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0092-experiment-figure-presentation.md#能推導的誤差棒都畫
  - 2026-11-23-phase-figures-physics-order.md
  - 2026-11-23-mist-trace-propagated-sem.md
basis:
  repo_commit: bb687cf5b3b37ee7379fb790f3d0e241bfeaa634
  external_sources: none
---

# CZ phase 的 contrast 標準誤

## 結論

2026-11-23，designer 將三個 phase 入口的 contrast 誤差棒排作獨立改動，依使用者已定的[可推導誤差棒規則](../adr/0092-experiment-figure-presentation.md#能推導的誤差棒都畫)。Local Z、普通及 heralded Conditional phase 的 Analyze 和 Live 都畫 ±1 shot SEM。Live 另加 contrast 圖，原有相位圖保留。

使用者 2026-12-20 裁定兩版 Conditional phase 和兩版 Local Z [只留相位圖](2026-11-23-phase-figures-physics-order.md#結論)，不再畫 contrast，本篇的圖和誤差棒都已移除。訊號變弱時，只看得到相位的誤差棒變長。

## 為什麼 Live 也要畫

[前次重排把 contrast 的棒留到續作](2026-11-23-phase-figures-physics-order.md#留下的問題)。當時 Analyze 的 X/Y 與相位有棒，向量長度只畫中心，Live 沒有 contrast 診斷。只改 Analyze，操作員採集中仍看不到 contrast 的抽樣誤差。Conditional phase 的 Live contrast 取最新有完整 X/Y 對的 train，不必等整個頻點的相位擬合。

兩個投影獨立取數，analysis 用同批計數沿非零向量的徑向傳遞各投影平均的變異。恰零沒有徑向方向，沿用 [MIST 在恰零時取最大方向的做法](2026-11-23-mist-trace-propagated-sem.md#為什麼傳遞共變異)；X/Y 獨立，所以這裡取兩者較大的 SEM。各實驗仍負責自己的圖和取數範圍。此次誤差估計只供呈現，不改 fit 權重或排程。

## 依據與限制

一階近似在弱 contrast 可能偏小，不能當作顯著性判準，也不含分類器或擬合參數的不確定度。原始裁決未入庫。
