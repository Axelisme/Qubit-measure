---
date: 2026-11-22
status: superseded
superseded_by: 2026-11-23-ge-post-classified-color.md
related:
  - 2026-11-22-ge-diagnostic-layout.md
  - ../adr/0092-experiment-figure-presentation.md#呈現規範
  - ../adr/0072-module-boundaries.md
  - ../../zcu_lab/v2/figure-style.md
basis:
  repo_commit: b76c2814aa104465467afe7a3850cf65e39daf70
  external_sources: none
---

# GE Post 的準備顏色與分類邊界

## 結論

2026-11-22，designer 代裁把兩個 GE Post 各用一張共格的原始 IQ 圖，按各 bin 的準備點數取多數色，平手取紫；分類邊界用線、中心用標記另畫。這項代裁當時沒經使用者覆核。翌日使用者改回準備分格，後續又[把格內顏色改為分類結果](2026-11-23-ge-post-classified-color.md)，共格方案已被取代。

## 當時怎麼分開準備和分類

舊圖按兩種準備分開，每個點的顏色表示分類結果。一種準備一格，無法用顏色在同一位置比較兩種準備的密度。共格後，一個 bin 若有 90 發 e 準備、10 發 g 準備，就畫紅色；不表示 90 發被分為 e。讀 g 準備分到 e 的比例要看 g prep 那一列。等距或都不在半徑內的 Other 由分類決定，和準備點數是否平手無關。

分類線另畫，重疊時保留裁切的圓弧及共用中垂線段。兩個矩陣、條件數和各準備的觀測比例仍在；數值、寫回、具名圖不改。[四格診斷圖](2026-11-22-ge-diagnostic-layout.md)的直方圖、分解和 assignment 屬 Primary，此處不動。兩個 core 各自排圖，共用 GE 繪圖工具；數值工具仍負責分類與矩陣。見 [ADR-0072 的實驗與接線分工](../adr/0072-module-boundaries.md#實驗計算與-gui-接線)及 [ADR-0092 的如實呈現規則](../adr/0092-experiment-figure-presentation.md#呈現規範)。

保留兩張分類或單色密度圖都不能在同格比較；單色密度圖還丟掉逐點分類色。共格圖不能逐點定位少數準備的分類；另加逐準備詳圖會增加具名圖的保存與驗收，等桌面走查證實需要再比較。Post、Data 的 `View figure` 和原生 PNG 仍留給使用者簽收。

## 後記（2026-11-23）

使用者認為沿用原本分格即可：左上只畫藍色的 g 準備密度，左下只畫紅色的 e 準備密度。兩格都疊分類線，右欄保留兩個矩陣。這版曾實作（`b81597089`），不是最後留下的圖。後續裁定保留分格，改以分類結果上色並更新圖例，見[現行 GE 的準備分格與分類色](../../zcu_lab/v2/figure-style.md#r4尺度跟著資料走)。原始裁定與討論未入庫。
