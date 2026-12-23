---
date: 2026-12-15
status: adopted
commit: 0408bf0136a9c8c0507e7f9807354876315736fd
modules:
  - lib/zcu_tools/simulate/adc
discussion: none
superseded_by: null
---

# ADC 平頂讀出的表重用與跳躍抽樣

**讀者：** framework-dev、agent。查閱平頂 ADC 快路的准入、捨入後援與速度。

## 核心思路

單 ADC、單平頂 tone、1 至 2 個不退化的腔 mode 且走 integrated projection chain 時，無跳的發次直接取表。有跳的發次在編譯的 CTMC wave 呼叫內做離散積分。每波先抽等待時間再抽目的態，事件、內容及 receiver noise 的順序不變。若有跳的 IQ 太接近半整數，用原路徑重算有跳發次。其他輸入用通用路徑。這裡的捨入重算與讀窗長度上限後來由[各樣點到窗尾的和](2026-12-23-adc-jump-tail-sums.md)取代，其餘沿用。

符合 [ADC raw plan 壽命](../adr/0094-simulation-readout.md#integrated-raw)的 active batch 可重用位元相同輸入的 driven solve。腔場基線只在同一 waveform 且 float64 pulse age 完全相等時重用，表最多 4 MiB。解調仍用原絕對時間。不共用含 noise 的結果，也不合併相近的時間。

## 實測

同一台 Colab CPU High-RAM 比較 `6a3cae3d6` → `0408bf013`。[FTF manifest](../../tools/data/experiment_wall_time/case-inputs.json) 的 `readout_chain_t1` 特徵場景取 24 態雙腔、16 events × 1,000 reps、每讀 304 個樣本。每次 materialize 的中位牆鐘，空 memo 152.760 → 52.705 ms，重用 memo 16.887 → 4.834 ms。兩者相減估建表為 135.872 → 47.871 ms，不是獨立插樁計時。32,000 個 int64 IQ 無差異。

同機原 manifest 用 seed 123、31 點、10 rounds、單 worker，各版在程序內暖機後計一次完整 Run。ADC materialize 9.197 → 2.557 s。另跑計數，候選 496／496 個 observer 准入，4,960,000 發全走快路。兩版未跳發次均為 4,876,586，合計跳躍均為 84,340 次。候選的捨入守門重算 27／4,960 個有跳受檢組。

## 為何採用

空 memo 與重用路徑都更快，整數輸出不變。重算使用同一組已抽樣的路徑，不多抽亂數。

## 留下的線索

守門比例只代表本次 seed 和輸入。不能用它估其他模型、多 ADC 或非平頂讀出的加速。
