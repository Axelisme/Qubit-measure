---
status: draft
---

# 演化算法的剩餘共用浴遷移

**讀者：** framework-dev、agent。查找尚未完成的共用浴遷移，以及哪些算法不在遷移範圍內。

## 共用 bath owner

**規則。** 演化層的長期目標是讓其餘留用的 secular family 和需要耗散的 guard 分批接上同一個 bath owner。若只刪除部分 family 而不遷移，留下的 family 仍各自取用耗散數值。先按 [family 去留規則](../0096-simulation-validation.md#family-去留合格只比耗時)決定是否留用，只遷移留用且尚未接入的 family。未接入的 secular family 不算同浴相干轉移。

尚未遷移的恆幅 family 接上 owner 時，保留原演化方法。已有精確 generator 一併演化 Hamiltonian 與浴時，不為接 owner 拆出浴半步，以免引入新的分裂誤差。這個共用浴不納入非 Markov bath 與非 secular 完整 `L`。共用浴與環境、獨立參考解的現行分工見 [ADR-0078〈算法內聚，共用數值有單一 owner〉](../0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner)，[Kernel 算法 owner](../../../lib/zcu_tools/simulate/evolution/kernels/README.md#算法-owner)說明現有算法取浴的方式；[Pareto 資料](../../../tools/data/family_pareto/README.md#family-優勢場景)記優勢場景、遷移重測及未找到優勢的候選，不是剩餘批次清單。

**依據。** 使用者 2026-12-06 裁定。[共同浴討論](../../discussions/2026-12-06-secular-coherence-transfer.md)保留首批取捨，不當作實作進度。
