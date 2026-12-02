---
date: 2026-12-02
status: active
superseded_by: null
related:
  - 2026-12-02-native-sweep-identity-and-selective-read.md
  - ../../zcu_lab/v2/experiment-authoring.md#1-在-core-直接寫出-pulse-序列與分析政策
basis:
  repo_commit: 48fc5725f41a9e8de6c90385d085f3e1c9c7a913
  external_sources: none
---

# Single-shot T1 的 gain 與 RF 分別決定分析座標

## 結論

兩個既有 adapter 各自取得分析輸入。Gain 有適用的 AC-Stark 係數時以平均光子數作圖，無係數時保留 gain。RF 在 GUI 和 Notebook 都以原始 MHz 作圖。兩種分析共用躍遷率擬合。Run、已保存的資料和 Native tag 不變。

## 問題

擴充掃描種類時，`c8cbec764` 把 `ac_coeff * gains**2` 改成 `ac_coeff * xs**2`，卻沒有限制 `xs` 是 gain。`$qubit.ext.ac_stark_coeff` 的單位是每 gain² 的光子數。把它乘上 RF 頻率平方不會得到光子數。原先的 MHz 軸標也掩蓋了數值已被換算。

## 比較過的選項

- 把座標政策放回各實驗。Gain 的係數只供 gain Analyze 使用。RF 用 MHz 畫擬合得到的速率。採用。
- 保留 RF 換算值，只改標籤為算式。不採用。這仍無法用圖上的橫軸讀出 RF 頻率。
- 只讓 RF GUI adapter 不傳係數。不採用。Notebook 直接呼叫 RF core 時仍能用同一係數錯換頻率。

## 留下的問題

RF 頻掃固定的是儀器 gain，腔內光子數會隨頻率變化。若未來需要以光子數比較 RF 結果，須另定適用的模型與校準。這次不做這項推導。

## 依據

2026-12-02，使用者：「根據實驗設計指南，在gui中應該拆成兩個實驗adapter，各自分析」。對 GUI 和 Notebook 一起修答：「可以，一起修。」原始問答未入庫。

沿用[實驗作者指南](../../zcu_lab/v2/experiment-authoring.md#1-在-core-直接寫出-pulse-序列與分析政策)的分工：adapter 解析來源，實驗 core 選分析政策。延續[掃描身分切分](2026-12-02-native-sweep-identity-and-selective-read.md)的兩個入口與 Native 格式。係數的單位和用途見 [AC-Stark 校準](../../zcu_lab/v2/singleshot/ac_stark/guide.md#next-step)。
