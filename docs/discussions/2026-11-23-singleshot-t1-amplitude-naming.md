---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0092-experiment-figure-presentation.md#呈現規範
  - ../adr/0071-coherence-units.md#pair-lifetime-與-manifold-model-t1
  - ../adr/0073-measure-form-derivation.md#form-的形狀與初值
  - 2026-11-23-singleshot-t1-relaxation-times.md
basis:
  repo_commit: d7911319985a4bfe17aec50b7ecb60953caa88b0
  external_sources: none
---

# Singleshot T1 以振幅分 T1／T1b

## 結論

2026-11-23，使用者裁定用振幅分主副模，普通與固定 tone 的 Single-shot T1 都以主模提案寫回。當時採用 e 準備、觀察 e 布居的擬合曲線；絕對振幅較大的模的時間記為 `t1`，另一個記為 `t1_b`。固定 tone 的 Stop 初值契約不變，舊值不重算。

## 取捨

[夜間代裁按衰減時間排序，固定 tone 提較短值](2026-11-23-singleshot-t1-relaxation-times.md)，但時間長短不能說明哪個模在 e 布居的振幅較大。使用者接受按 e 準備的 e 布居選模，也允許用所有準備與布居曲線的總振幅。Designer 選前者，因這就是要解讀的 T1 曲線，不需加總其他觀察量。Designer 的方案在同振幅時取較長的時間並記 log；近似相等如何判定見[`excited_population_decay_times` 的振幅比較](../../lib/zcu_tools/analysis/fitting/multi_decay.py)。

兩版 Analyze 的圖以 µs 標 T1、T1b，並保留 reduced χ²。Core 報模型時間，adapter 提案；普通版新增 `$qubit.t1`，固定 tone 沿用 `$qubit.ext.t1_with_tone`，兩者都用主模。這是模型衰減時間，不以 [ADR-0071 的 pair lifetime](../adr/0071-coherence-units.md#pair-lifetime-與-manifold-model-t1)取代。

## 依據與限制

使用者的問答未入庫。曝光 Stop 的初值不保證布居到指定 plateau。接受寫回才更新保存值，不重填已開表單；[下次建立初值的來源](../../zcu_lab/v2/measure-authoring.md#t1-與等待)另有說明。查[主副模和同值處理](../../zcu_lab/v2/singleshot/t1/guide.md#read-the-figures)、[固定 tone 的寫回與曝光初值](../../zcu_lab/v2/singleshot/t1_tone/guide.md#next-step)及 [ADR-0092 的品質值與 Writeback 分工](../adr/0092-experiment-figure-presentation.md#呈現規範)。
