---
status: draft
---

# 演化算法的剩餘共用浴遷移

**讀者：** framework-dev、agent。查找尚未完成的共用浴遷移，以及哪些算法不在遷移範圍內。

## 共用 bath owner

**規則。** 演化層的長期目標是讓其餘留用的 secular family 和需要耗散的 guard 分批接上同一個 bath owner。若只刪除部分 family 而不遷移，留下的 family 仍要各自維護耗散計算。先按 [family 去留規則](../0096-simulation-validation.md#family-去留合格只比耗時)決定是否留用，不先改可能刪除的 family。

遷移保留各 family 的演化方法。若一個 family 在自己的模型內已用同一個 generator 一併演化 Hamiltonian 與浴，不為接共用 owner 拆出獨立浴半步，以免引入新的分裂誤差。這個共用浴不納入非 Markov bath 與非 secular 完整 `L`。現行接縫見 [ADR-0078〈算法內聚，共用數值有單一 owner〉](../0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner)，[Kernel 算法 owner](../../../lib/zcu_tools/simulate/evolution/kernels/README.md#算法-owner)說明現有算法取浴的方式；[Pareto 資料](../../../tools/data/family_pareto/README.md#family-優勢場景)記優勢場景、遷移重測及未找到優勢的候選，不是剩餘批次清單。

**依據。** 使用者 2026-12-06 裁定。[共同浴討論](../../discussions/2026-12-06-secular-coherence-transfer.md)保留首批取捨，不當作實作進度。
