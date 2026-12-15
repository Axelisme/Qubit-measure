---
date: 2026-11-20
status: active
superseded_by: null
related:
  - lib/zcu_tools/program/v2/timeline.py
  - lib/zcu_tools/program/v2/_timeline_macros.py
  - lib/zcu_tools/program/v2/read_axes.py
  - docs/adr/0083-program-macros-and-timelines.md
  - docs/discussions/2026-11-20-timeline-forward-jumps.md
  - docs/discussions/2026-11-20-timeline-path-state.md
basis:
  - "repo@db00dbe6e：PathState 已落地；13 個 zcu_lab 呼叫端手動 set_reads_per_shot；read_axes、chain_cycle、chain_readout、rpi 各自比對路徑讀取數"
  - "QICK asm_v2 Trigger.preprocess 逐一累加 ro_chs[ch]['trigs']；QickProgramV2.set_reads_per_shot 直接覆寫該值"
  - "使用者 2026-11-20 的問答；原始掃描紀錄未入庫，必要數字與結論寫在正文"
---

# Timeline 編譯器推算每發 ADC 讀取數

## 結論

2026-11-20，使用者同意由 timeline 編譯器算每發的 ADC 讀取數，並選擇在**每個 Branch 出口**逐 ADC 核對各 case，而不是等到整發結束才比總數。這項修改排在 [PathState](2026-11-20-timeline-path-state.md) 之後、往後跳轉之前。[ADR-0083〈每發 ADC 讀取數〉](../adr/0083-program-macros-and-timelines.md#每發-adc-讀取數)記錄編譯與 buffer 配置的分工。

## 問題

QICK preprocess 按原始碼計 trigger，會加總所有 Branch case，卻只計 Repeat body 一次。當時 13 個 `zcu_lab` 呼叫端在 build 後靠 `set_reads_per_shot` 指定實際數字。值填錯會讓硬體 buffer 形狀錯誤，CPU 模擬器要到 `Outputs.finish` 才能發現。`read_axes`、`chain_cycle`、`chain_readout`、`rpi` 也各自實作了路徑計數檢查。

## 考慮過的選項

如果只比整發總數，可以允許同一 selector 的兩個 Branch 互補，第一個在 case 0 讀、第二個在 case 1 讀。這要追蹤 selector 相關性，列舉可行路徑；加入跳轉後路徑數會乘開，也不能用後續補讀滿足 label 入邊的檢查。當時沒有 `zcu_lab` 實驗採用互補寫法。掃描找到兩個需改寫的測試：`test_correlated_branches_keep_one_selector_choice_for_the_whole_path` 測互補 case；`test_unknown_branch_local_adc_tail_closes_at_runtime_with_constant_shell_wait` 只在 case 0 讀 ADC。後者只有 case 0 觸發。

Branch 從同一個入口編每個 case，含省略的空 case。計數進 `PathState`，各結構自己合流。固定次數 Repeat 以單輪增量乘圈數，執行期才知道次數的 Repeat 不能讀 ADC；上下界相同則按固定次數算。[編譯值寫入 QICK 的欄位與 Repeat 限制](../../lib/zcu_tools/program/v2/README.md#原生寫法與具名-timeline)見 Program README；[`TimelineProgramV2.set_reads_per_shot`](../../lib/zcu_tools/program/v2/timeline.py)只核對，不符時拋 `ValueError` 並列出手動值與編譯值。保留手動覆寫會掩蓋漏掉的 trigger。

## 計數不是讀取索引

Macro 包裝層取 QICK `trigs` 的前後差值，因此能計到原生 trigger、module readout 及 QICK 內部 macro 的 trigger。若只讓 `observe_readout_paths` 掃原始碼，內部 trigger 會漏掉。但 [`shot_sums` 的讀取索引](../../lib/zcu_tools/program/v2/read_axes.py)由 emit tag 或 module 名稱對應到讀取位置，跟控制流的跳轉 label 不同。如果它選的 ADC 在原始碼中可見的 trigger 數與編譯結果不同，仍須報錯，因為不能跨過不可見的 trigger 替 label 判定讀取索引。這不是另一套路徑相等規則。

## 落地與限制

移除 13 個手動宣告。變更前後編譯的 15 次 build 中，自動值全部等於舊手動值；13 張離線 run 的圖逐 byte 相同。四個 consumer 不再檢查路徑讀取數，仍檢查 label、讀取索引與 ADC 設定。只測舊檢查的測試刪除；其餘受影響測試改成每個 Branch 都平衡，保留原測試目的。

Raw ASM 的 trigger 不經 macro 記帳，仍由 CPU 模擬器在 [`Outputs.finish`](../../lib/zcu_tools/program/v2/simulation/_compiled_output.py) 逐發比對實際觸發數與 `trigs`。本文沒有記實機遇到 raw ASM 觸發時如何失敗。後續 [label 入邊的合併規則](2026-11-20-timeline-forward-jumps.md#第一版跳轉的範圍與代裁)也沿用逐 ADC 相等的規則；同篇[後記](2026-11-20-timeline-forward-jumps.md#後記)記使用者覆核。

## 依據

盤點以 frontmatter 的 `db00dbe6e` 為基準，原始掃描紀錄未入庫。

## 後記

舊紀錄把這兩個測試都列成整發總數相同。核對 `db00dbe6e` 的測試，第二例每發在 case 0 讀 1 次、其餘 case 讀 0 次。只有互補 Branch 的第一例能靠後續補讀維持整發總數。
