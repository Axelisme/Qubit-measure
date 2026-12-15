---
date: 2026-11-21
status: active
superseded_by: null
related:
  - 2026-11-21-chain-readout-spacing.md
  - ../adr/0073-measure-form-derivation.md
  - ../adr/0083-program-macros-and-timelines.md
basis:
  repo_commit: 3d73c92afee38e41c783b10777a7ca248344617c
  external_sources: none
---

# Chain length 掃描固定 pulse 與 ADC window 的長度差

## 結論

2026-11-21，使用者裁定 `chain_length` 在各點保持 pulse 和 ADC window 的長度差。Pulse 長度是當點 window 加上可編輯的 `length_margin`。Open／Reset 從擷取的 `$resonator.module.readout` 取得差值，沒有模組才由 readout 範本帶入。擷取到模組卻解析不到長度時，差值留空，須先填才能 Run。唯讀飛行時間不再放在 cfg；[時序初值討論](2026-11-21-readout-timing-defaults.md)記錄了 cfg 升到 6.0、不轉換舊 cfg 的取捨。舊結果仍能載入 moments 重做分析，舊 cfg 不還原。

## 為什麼用模組的差值

[前次的公式](2026-11-21-chain-readout-spacing.md)用 trigger offset、飛行時間和 0.11 µs 的緩衝，讓 pulse 抵達 ADC 的尾端晚於關窗。但操作員原本已用模組的兩個長度決定想保留的差值。為此掃描再提供一個不能編輯的飛行時間沒有必要；讓飛行時間變成可編輯也沒有消除這個欄位。

一律使用 0.03 µs 雖然少一個輸入，卻留不住為 ring-up 延後開窗的設定。例如 [FTF fixture 的 R1 讀出](../../tools/data/experiment_wall_time/fixture/result/ftf-demo/library.yaml) 在 1.111 µs 開窗，飛行時間約 0.387 µs；若只加 0.03 µs，pulse 抵達 ADC 的尾端比關窗早約 0.69 µs。使用者把這個常數留在[讀出範本](2026-11-21-readout-template-window-margin.md)，不把它強加給已有模組。由模組取值再讓操作者編輯，符合 [ADR-0073 的固定來源和初值責任](../adr/0073-measure-form-derivation.md#捕捉來源與使用時驗證)。

## 適用範圍

Pulse 和 window 同增同減。若原模組已覆蓋窗口，且 trigger offset 和 pre-delay 不變，只剩兩者各自的時脈量化可能改變覆蓋。固定差值不會修正過早的觸發、原模組的覆蓋不足或不合適的輸入。當時 guide 要求核對開窗與關窗，檔案 `zcu_lab/v2/twotone/ro_optimize/chain_length/guide.md` 後來刪除。

讀出 pulse 後仍只等 `post_delay`，不再額外等 ADC 關窗。[ADR-0083 的 timeline 與 ADC 檢查](../adr/0083-program-macros-and-timelines.md#timeline-只存結尾與-reference-分開)沒有改，FTF 的抵達時間模型也沒有改。R1 算例用入庫的 `ftf-demo/initial` 模組及 resonator 校準；裁決的原始工作檔未入庫。
