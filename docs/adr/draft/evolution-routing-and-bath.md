---
status: draft
---

# 共用耗散的遷移契約

**讀者：** framework-dev、agent。查找已裁定但尚未實作的共用 bath owner 契約。

## 共用 bath owner

已遷移的 family（含單音 `floquet_period`）、浴半步與 guard，以及獨立參考解和環境的現行契約，見 [〈算法內聚，共用數值有單一 owner〉](../0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner)。

**規則。** 其餘留用的 family 與需要耗散的 guard 分批改由同一個 bath owner 取數值。

**例子。** 遷移尚未接上 owner 的恆幅 family 時，保留它的演化方法。若 kernel 與 guard 都需要浴數值，兩者各向 owner 取用。

**邊界。** 這是演化層的長期目標。單音 `floquet_period` 的遷移不涵蓋雙音 `floquet`。其他 family 在去留判定後分批遷移，要刪的不遷。未遷的 secular family 不算相干轉移。非 Markov bath 與非 secular 完整 `L` 不納入。

**否決的選項。**
- 一次遷完所有 family：會先改可能刪除的 family。
- 只靠刪 family 降維護成本：其餘 family 仍各自讀耗散。
- 把 bath 一律拆成獨立半步：拆開已有的精確 generator 會引入分裂誤差。

**依據。** 使用者 2026-12-06 裁定。見[分批遷移討論](../../discussions/2026-12-06-secular-coherence-transfer.md#問題)。
