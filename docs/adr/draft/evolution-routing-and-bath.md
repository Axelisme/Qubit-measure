---
status: draft
---

# 共用耗散的遷移契約

**讀者：** framework-dev、agent。查找已裁定但尚未實作的共用 bath owner 契約。

## 共用 bath owner

首批 `t4` 與獨立參考解已支援共同浴。現行規則見 [ADR-0078〈算法內聚，共用數值有單一 owner〉](../0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner)。

**規則。** 遷移後，各 family 與 guard 只經同一個 bath owner 讀耗散。環境提供數值模型，不直接呼叫 owner。

**例子。** 遷移某個留用的 secular family 時，該 family 和它的 guard 改從共用 owner 取所需耗散數值。環境仍只交 `SecularModel`。

**邊界。** 這是演化層的長期目標。其他 family 在去留判定後分批遷移，要刪的不遷。未遷的 secular family 不算相干轉移。非 Markov bath 與非 secular 完整 `L` 不納入。

**否決的選項。**
- 一次遷完所有 family：會先改可能刪除的 family。
- 只靠刪 family 降維護成本：其餘 family 仍各自讀耗散。
- 把 bath 一律拆成獨立半步：拆開已有的精確 generator 會引入分裂誤差。

**依據。** 使用者 2026-12-06 裁定。見[分批遷移討論](../../discussions/2026-12-06-secular-coherence-transfer.md#問題)。
