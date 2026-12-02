---
date: 2026-12-03
status: active
superseded_by: null
related:
  - ../../zcu_lab/workflows/README.md
  - ../../zcu_lab/v2/figure-style.md
  - ../../zcu_lab/workflows/overnight/trend.py
  - ../../zcu_lab/workflows/overnight_mux/trend.py
basis:
  repo: [7153e5510]
  external: none
---

# Workflow 趨勢圖用點與誤差棒

## 結論

使用者選擇用實心點加誤差棒畫逐輪估計值，用空心點畫每輪採用的設定值，兩者都不連線、不畫階梯，缺值留空。
當時決定另開小任務，先改 `overnight` 和 `overnight_mux`，並把規則寫在 [workflow README〈逐輪趨勢圖只畫點與誤差棒〉](../../zcu_lab/workflows/README.md#逐輪趨勢圖只畫點與誤差棒)。
使用者在 2026-12-03 選了「9a 10a」，在確認整輪共同理解時答「可以」。

## 問題

2026-12-03，在規劃 CZ 週期重校 workflow 的逐輪趨勢圖時，使用者問：「其實我沒有很喜歡階梯線，我認為overnight應該用帶誤差散點圖比較好，你認為呢？」
當時兩個 Overnight workflow 把各輪的 T1 和 T2 Echo 連成線。紀錄已有擬合誤差，圖卻沒有畫，操作員難以判斷差異是真實變化還是擬合雜訊。

## 考慮過的選項與比較

圖的畫法比較了折線、階梯線和帶誤差棒的散點。散點保留每輪各自的估計，誤差棒讓讀者把輪間差異和各輪的擬合不確定度放在一起看。
設定值比較了只畫空心點，或再加一條淡線串起空心點。用空心點和同輪實心點對照，就能看出 CZ 重校採用的移動平均落後本輪估計多少。

改圖的時機比較了現在另開小任務、併入 CZ 週期重校任務，或只登待辦。兩個 Overnight workflow 已有逐輪誤差，先改圖不必等 CZ 重校的前置工作。

## 被否決的選項與理由

- 折線暗示兩輪之間有連續變化，階梯線暗示估計值維持到下一輪。每輪是獨立估計，輪間沒有量測，兩種線都會畫出沒量到的值。
- 淡線會讓逐輪設定值看起來在輪與輪之間連續變化。要比較估計值與設定值，看同一輪的實心點和空心點就夠了。
- 併入 CZ 重校會讓原可先做的改圖等到前置工作完成。只登待辦則會留下兩種畫法並存的債務。

## 留下的問題

CZ 週期重校的圖留到該 workflow 實作時，沿用同一套畫法。

## 依據

討論以 `7153e5510` 的兩份趨勢圖實作為起點。原始討論工作檔未入庫。

- 遵循 [figure-style R11](../../zcu_lab/v2/figure-style.md#r11一維資料的逐點誤差棒)：有逐點不確定度就畫棒。這裡的 T1 和 T2 Echo 用各輪的擬合誤差，不是 shot SEM。
- 區別 [figure-style R8](../../zcu_lab/v2/figure-style.md#r8圖型對應資料)：它的連線規則處理單輪的一維掃描，這裡比較的是各輪獨立估計。
