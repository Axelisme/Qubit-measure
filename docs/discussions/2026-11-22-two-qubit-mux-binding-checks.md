---
date: 2026-11-22
status: active
superseded_by: null
related:
  - 2026-11-22-two-qubit-identity-and-neutral-positions.md
basis:
  repo:
    review_base: 85e48d392961e9d990797febc27b761ea4b30fca
    review_candidate: 869a4b20c4ec942e3a207a2fdfd0f92c8183b177
---

# Two-qubit 在開表與轉 cfg 時各驗一次 mux

## 結論

設計者 2026-11-22 代裁，使用者 11-23 覆核：Open／Reset 驗固定 capture 裡的有序元件連結和已綁 readout；Form 轉成 cfg 後，用同一份 capture 比對實際 readout 的完整 tone 數。不合就在 `readout` 回 `FormErrors`，不交付 cfg。[ADR-0069〈只驗實驗所需的能力〉](../adr/0069-experiment-core-and-frontends.md#只驗實驗所需的能力)記現行分工。

## 兩次檢查各擋什麼

候選只驗兩顆 qubit 在 group 且已綁 readout 等長，交換 `resonators` 順序也能開表，分類位置卻可能錯。第一次沿用 [mux group 的有序拓撲](../adr/0072-module-boundaries.md#mux-group-是實驗室的-component-定義)，逐項比 `qubits[i].resonator` 和 `resonators[i]`、驗元件大類，不限制物理子種類，也不改 onetone 無 qubit 的 bring-up。

第二次才知道最終 ref 或 inline 是什麼。三成員 group 只選 0／1 時，操作者可以換成有效的二 tone readout，兩個 index 仍然合法，core 看不到第三個成員。家族在公開 Form 轉換入口先保留原 lowering 的錯誤，成功才核對完整數量。Refresh 重建 capture 和隱藏位置，用新來源檢查保留下來的草稿。

## 為什麼不改 core、路由或編輯器

只在 `adapter.run` 驗仍在 acquisition 前，但 RunContext 當時沒有 Form capture，recipe readiness 也不會提前拒絕。鎖 slot 或 selector 會拿掉手填和換源，仍不能證明物理身分。逐 tone 核對 ADC 可抓某些路由交換，不能證明 tone 對應的元件和校準。若要辨識同長來源，library 與 inline 都得有顯式 tone owner，會改資產和編輯契約。等長不代表順序正確，仍由操作員確認。這次不用通用校驗 hook，也不改 Qt 錯誤呈現；Qt 當時能擋 Run，但不能保證把只在 lowering 才出現的錯誤畫在欄位旁。

原調查與離線驗收未入庫。驗收用真 joint_readout 的 Form／Resource，查兩 tone 範本、明示來源的三成員合成變體，以及換成較短 ref／inline 時的拒絕與恢復。未開畫面、啟動實驗或讀硬體。[Lab 的 mux 綁定驗證](../../zcu_lab/v2/support/measure/README.md#mux-綁定驗證)說明第一道拓撲檢查，[家族 Form](../../zcu_lab/v2/support/measure/paired_qubits.py)實作第二道 tone 數檢查和 `FormErrors`。
