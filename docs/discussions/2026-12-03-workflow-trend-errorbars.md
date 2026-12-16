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

2026-12-03，使用者選擇用實心點和誤差棒畫逐輪估計，用空心點畫當輪採用的設定。缺值留空，不畫連線或階梯。當時決定另開小任務先改 `overnight` 和 `overnight_mux`；CZ 週期重校的圖留待該 workflow 實作時沿用。

## 為什麼逐輪只畫點

討論從 CZ 週期重校開始。當時兩個 Overnight workflow 把每輪的 T1 和 T2 Echo 串起來。有擬合誤差可用，卻沒有畫出來。這裡的誤差是各輪的擬合不確定度，不是 shot SEM。

- 折線暗示輪間連續變化，階梯線暗示一輪的估計維持到下一輪。輪間沒有量測；實心點配誤差棒才看得到兩輪差異相對於各輪擬合誤差的大小。
- 也不在空心點間加淡線，以免暗示設定值在兩輪間連續變化。實心點和空心點並列，就能看出 CZ 重校採用的移動平均落後當輪估計多少。
- 併入 CZ 重校得等前置工作，Overnight 的逐輪誤差當時就有。只登待辦則會留下兩種畫法並存。

## 依據

以 `7153e5510` 的 Overnight 趨勢圖為起點，原始討論未入庫。現行畫法見 [workflow 逐輪趨勢圖](../../zcu_lab/workflows/README.md#逐輪趨勢圖只畫點與誤差棒)；沒數值時的圖上診斷見 [Overnight](../../zcu_lab/workflows/overnight/trend.py)及 [Overnight Mux](../../zcu_lab/workflows/overnight_mux/trend.py) 的繪圖入口。誤差棒遵循 [R11](../../zcu_lab/v2/figure-style.md#r11一維資料的逐點誤差棒)；[R8](../../zcu_lab/v2/figure-style.md#r8圖型對應資料) 的連線取捨是單輪的一維掃描，不是逐輪估計。
