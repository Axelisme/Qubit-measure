---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0073-measure-form-derivation.md#掃描初值的點數
  - ../adr/0096-simulation-validation.md#模擬器速度目標
  - 2026-11-23-simulator-speed-per-point.md
basis:
  repo_commit: 61137266ed954456448764f5d2da0ce23a997fd9
  external_sources: none
---

# 等距掃描初值每軸至少 31 點，置中的用奇數

## 結論

使用者 2026-11-23 裁定等距 Range 的初值每軸至少 31 點；以參考值為中心才要求奇數，讓網格取到中心。新開表單給建議初值，不拒絕操作員填偶數或更少點，不重寫已存 cfg。待填單點佔位和 protocol 定的離散序列不在範圍內。現行做法見 [ADR-0073〈掃描初值的點數〉](../adr/0073-measure-form-derivation.md#掃描初值的點數)。

## 為什麼不只改單軸

使用者看到 10 點 ramp 覺得太少。置中的偶數網格則讓中間兩點分居中心兩側。多軸同樣逐軸套用，即使點數乘積上升：Raman g-f 從 11×10 改成 31×31，是 110→961 點，同樣 reps 與 rounds 下每輪取更多點。當時沒有逐實驗重量實機時間；採集成本仍取決於點數、reps 和 rounds。[同日的模擬速度取捨](2026-11-23-simulator-speed-per-point.md)改用每格點比較，正常場景用每軸至少 31 點攤平固定成本。現行分母見 [ADR-0096〈模擬器速度目標〉](../adr/0096-simulation-validation.md#模擬器速度目標)。

CPMG 的 pulse count、RB 的 `LogPoints` depth 和雙 qubit RB 的 depth／seed 清單由 protocol 決定，使用者確認不一起加點。原盤點和問答未入庫。
