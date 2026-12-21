---
date: 2026-11-23
status: active
superseded_by: null
related:
  - 2026-11-20-heralded-experiment-pruning.md#後記
  - 2026-11-23-phase-figures-physics-order.md
  - ../../zcu_lab/v2/two_qubit/rb_heralded/guide.md#read-the-figures
  - ../../zcu_lab/v2/two_qubit/conditional_phase_heralded/guide.md#read-the-figures
basis:
  repo_commit: 2b8f628c31a181dfd9fe187859408c9f4d236c7e
  external_sources: none
---

# Heralded RB 與 conditional phase 合併顯示 gg、ee

## 結論

2026-11-23，使用者決定合併 Heralded RB 和 Conditional phase 的 gg、ee 顯示，Live 和主圖都改，分組曲線放到診斷。存檔、聯合擬合與寫回不變。Conditional spectroscopy 的[準備後四個 herald 分支](2026-11-23-heralded-conditional-spectroscopy.md#為什麼把-herald-放在-xπ-後)各自就是分析對象，[不合併估共用量](2026-11-20-heralded-experiment-pruning.md#後記)。次日 RB 和 Conditional phase 的主估計與主圖才把已存的 ge、eg 一併納入，見後記。

使用者 2026-12-20 裁定 Conditional phase 不再畫分組曲線和其他診斷圖，合併顯示保留。各組計數仍存檔。現行做法見[指南](../../zcu_lab/v2/two_qubit/conditional_phase_heralded/guide.md#how-the-four-states-become-one-phase)。

使用者同日裁定 Heralded RB 也不再畫分組曲線和 herald 比例圖，合併顯示保留。Herald 後加了 X mask，四組的 shots 比例不隨 depth 改變，所以合併曲線改用每臂一組固定權重，取代下文逐深度的權重。現行做法見[指南](../../zcu_lab/v2/two_qubit/rb_heralded/guide.md#how-the-four-states-become-one-fidelity)。

## 怎麼讓線和點表示同一個量

使用者說：「有些實驗我通常不在意gg還是ee，我在意的是相同還是相異」。兩張主圖各有要交代的共用量：RB 看回歸如何衰減，Conditional phase 看對齊後的共用相位斜率。使用者選了合併顯示，designer 另外裁定點和線如何用同一組權重：

- **RB。** 各 arm 在同一深度合併回到原態的次數，除以 gg 和 ee herald 的總發數。擬合線以同深度的有效計數加權組合原聯合擬合的兩個預測；沒有 herald shots 就不估權重，有效深度間插值。比例固定時仍是同一衰減常數的單指數。若各 arm 只用一組固定權重，比例隨深度變時，點與線的差就不是同一觀測量的殘差。
- **Conditional phase。** 依實際 spectator 態，先把 ee 的投影與 gg 對齊再合併計數，Live 和主圖對每種 spectator 態各留一組合併結果。[推導順序](2026-11-23-phase-figures-physics-order.md)的前兩格改用合併投影。累積相位的線用同一批計數加權聯合擬合的預測向量，再取角度；測點以該線選擇 360° 分支，不增加擬合。只用 gg 的 offset 線會把組間 offset 差誤讀為殘差，只留點又讀不出兩條斜率如何相減。第三格仍用聯合斜率差找 π 交點。

## 依據與後記

改版起點為 `2b8f628c3`；原始裁決未入庫。2026-11-24，兩個入口搬入[獨立 heralded 家族，主估計從 gg、ee 擴成四類](2026-11-24-heralded-family.md#各入口怎樣用多類資料)。現行讀法見 [RB 的圖](../../zcu_lab/v2/two_qubit/rb_heralded/guide.md#read-the-figures)及 [Conditional phase 的對齊和合併](../../zcu_lab/v2/two_qubit/conditional_phase_heralded/guide.md#read-the-figures)。
