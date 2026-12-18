---
status: draft
---

# 演化算法的共用浴遷移紀錄

**讀者：** framework-dev、agent。查找共用浴遷移的完成範圍和排除項。

## 共用 bath owner

最後一批遷移包含 `slow_envelope`、`single_tone_rwa`、`dyson`、`multitone_rwa`。留用的 secular family 及其讀耗散的 guard 已接上共用 bath owner。各族的現行取法見 [Kernel 算法 owner](../../../lib/zcu_tools/simulate/evolution/kernels/README.md#算法-owner)；優勢場景和重測見 [Pareto 資料](../../../tools/data/family_pareto/README.md#family-優勢場景)。

非 Markov bath 與非 secular 完整 `L` 不屬於這次遷移。環境、共用浴、獨立參考解的分工及完整 `L` 的責任見 [ADR-0078〈算法內聚，共用數值有單一 owner〉](../0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner)。

[共同浴討論](../../discussions/2026-12-06-secular-coherence-transfer.md)保留首批取捨，不當作實作進度。
