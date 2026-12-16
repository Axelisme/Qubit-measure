---
date: 2026-11-22
status: active
superseded_by: null
related:
  - ../../lib/zcu_tools/program/v2/README.md#mux-iq-sums
  - ../adr/0092-experiment-figure-presentation.md#呈現規範
  - ../../lib/zcu_tools/program/README.md
basis:
  repo_commit: a90cb66bbaa7e5269572d375fef321936dbeb3cc
  external_sources: none
---

# Mux 逐 tone 校正 IQ 矩與 R11

## 結論

使用者 2026-11-22 要的是點平均的標準誤。[R11〈一維資料的逐點誤差棒〉](../../zcu_lab/v2/figure-style.md#r11一維資料的逐點誤差棒)說明這和逐發散布、擬合誤差的區別。

Designer 代裁 Mux Amp Rabi、Len Rabi 與 T1 明示選用 `mux_iq_sums`：每 tone 用同一批校正 shots 算平均和線性投影的 SEM，只合併完成 rounds。Native 可選存矩，mean-only 舊檔仍可讀。這些 reducer 與保存取捨當時未經使用者覆核。[Program v2〈Mux IQ sums〉](../../lib/zcu_tools/program/v2/README.md#mux-iq-sums)說明參與條件及回傳順序。

## 為什麼從同批 shots 算六矩

原本平均沒有估計逐點誤差所需的矩。每 tone 歸約六矩就能重建平均和投影 SEM，不必保存逐發 IQ，也不用把另一批 raw 的誤差配在 compact mean 上。不能假定 compact 和 raw 用同 seed 就會抽到相同 IQ。當時以選取順序對應資料與棒：先選 tone 1 再選 tone 0，第一列兩者都來自 tone 1，不按 ADC 編號重排。

比照[單 ADC 的校正矩方案](2026-11-22-amp-rabi-shot-moments.md)，另開狹窄的多 tone opt-in，不改單 ADC 或一般 acquire。不算跨 tone 外積，不納入 mask 或多次讀取，三個實驗用不到。完成輪的通用分工見 [ADR-0093](../adr/0093-acquisition-reduction-and-masks.md#round-在取數端歸約)。

## 當時未驗與依據

離線驗了各 ADC 不同非零 offset、當輪 PFB 校正與中斷輪，另用實際 T1 實驗的兩 tone 檔驗 Native、mean-only 舊檔和 Labber。Mux Ramsey／Echo 的接合延期；實機 offset、Stop 和呈現待驗。這次不以輸入均值的 SEM 充當非線性分數的不確定度；本案只驗同批點平均，沒有傳遞衍生量的不確定度。原始討論及離線工件未入庫。

## 後記（2026-11-23）

使用者覆核並接受 reducer 與保存取捨，只補充可由變異矩陣推導的反演量也要畫誤差棒。
