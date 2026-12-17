---
date: 2026-11-21
status: active
superseded_by: null
related:
  - 2026-11-21-chain-length-fixed-margin.md
  - 2026-11-21-readout-template-window-margin.md
  - ../adr/0073-measure-form-derivation.md
  - ../adr/0083-program-macros-and-timelines.md
basis:
  repo_commit: c45c98a2fb834eca834b213aff2ec4105b8c5d0c
  external_sources: none
---

# Rπ length 沿用讀出模組的長度差

## 結論

2026-11-21，使用者認為 Rπ length 與 chain length 的問題相同，裁定比照 [chain length 的固定長度差](2026-11-21-chain-length-fixed-margin.md)。每點 pulse 長度用 ADC window 加可編輯的 `length_margin`。Open／Reset 從擷取的 `$resonator.module.readout` 帶入差值，沒有模組才用範本。[同日初值討論](2026-11-21-readout-timing-defaults.md)說明取不到長度就留空的行為。Cfg schema 從 3.0 升到 4.0，不轉換舊 cfg；舊結果仍可載入分析。

## 比較

原先每點都在 ADC window 上加 0.11 µs。若模組因 ring-up 已延後開窗，這個公式會縮短模組原為延後開窗保留的 pulse。一律換成讀出範本的 0.03 µs 一樣會丟掉模組原有的差值。只有沒有模組可擷取時，才用[新建範本的差值](2026-11-21-readout-template-window-margin.md)。

採用模組差值，操作者可改值，掃描時 pulse 與 window 一起增減。這沿用 [ADR-0073 的固定來源與簡單推導](../adr/0073-measure-form-derivation.md)。不採 `ro_optimize/length` 的固定 RF 長度：後者的目的正是用同一 pulse 長度比較不同的 ADC window。

## 不變的行為

差值不會修正原模組的觸發時序。Rπ length 用固定 π pulse 和讀出 R 輪流播放，沒有 reset 或 relax delay，從讀出的相關量比較各 window 的 alternating-contrast score。從 R 到 π 的等待仍從 RF pulse 結束起算，不另等 ADC 關窗，遵循 [ADR-0083 的 timeline 規則](../adr/0083-program-macros-and-timelines.md#timeline-只存結尾與-reference-分開)。既有 Rπ sums 與分析契約沒有改。當時每個 window 保存一列 35 欄的 `rpi_sums`，含完成的循環數、讀取數、18 個矩總和及 15 個配對計數。

當時的 Rπ length guide（`zcu_lab/v2/twotone/ro_optimize/rpi_length/guide.md`，basis commit 的檔案，現已刪除）記錄表單、序列和保存契約。原始任務工作檔未入庫。
