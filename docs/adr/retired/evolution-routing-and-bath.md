---
status: retired
---

# 共用耗散的遷移契約

**讀者：** framework-dev、agent。查找共用 bath owner 分批遷移的歷史裁定。

## 共用 bath owner

接線已完成：最後一批是 `slow_envelope`、`single_tone_rwa`、`dyson` 與 `multitone_rwa`。現行 family、guard、獨立參考解與環境契約見 [ADR-0078](../0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner)。以下保留當時的分批准則。

**規則。** 留用的 family 與需要耗散的 guard 分批改由同一個 bath owner 取數值。

**例子。** 遷移尚未接上 owner 的恆幅 family 時，保留它的演化方法。若 kernel 與 guard 都需要浴數值，兩者各向 owner 取用。

**邊界。** 這次分批接線只遷移去留判定後保留且尚未接入的 secular family。遷移前的逐元素近似不算相干轉移。非 Markov bath 與非 secular 完整 `L` 不納入。

**否決的選項。**
- 一次遷完所有 family：會先改可能刪除的 family。
- 只靠刪 family 降維護成本：其餘 family 仍各自讀耗散。
- 把 bath 一律拆成獨立半步：拆開已有的精確 generator 會引入分裂誤差。

**依據。** 使用者 2026-12-06 裁定。見[分批遷移討論](../../discussions/2026-12-06-secular-coherence-transfer.md#問題)。
