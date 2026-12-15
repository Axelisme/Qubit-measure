---
date: 2026-12-15
status: adopted
commit: 908c97327f8e4a19bb8daaaa98d8c31c53ff3de4
modules:
  - lib/zcu_tools/simulate/evolution
discussion: none
superseded_by: null
---

# 單段 DC 續接直接建規劃表

**讀者：** framework-dev、agent。判斷哪些演化輸入能省掉通用的段表合併。

## 核心思路

每列只有一段 DC 續接，且沒有 track、envelope、載波 fold、flux waveform 或顯式選路時，`routing.plan` 直接建 `SegmentTable`。不用逐 batch 排序、去重、補齊及合併。快路保留點 ID、shift 登記、DC 初態對齊、Stark 反序診斷、取消檢查與 input digest。其他輸入走通用路徑。

## 實測

同一台 Colab CPU High-RAM 比較 `6a3cae3d6` → `0408bf013`。從 [FTF manifest](../../tools/data/experiment_wall_time/case-inputs.json) 的 `readout_chain_t1` 擷取 24 態、24 列規劃。每列的 DC 續接長 48.551 µs。預先載入模型，計每次 `routing.plan` 到算完 input digest 的牆鐘中位數：18.205 → 1.790 ms。前後 geometry 與 digest 逐位相同。

同機原 manifest 另跑 31 點、seed 123、單 worker 的完整 Run，各版在程序內暖機後計一次。演化分項含規劃，為 9.977 → 4.118 s。這個分項不是單獨的規劃計時。

## 為何採用

覆蓋目標場景的單段輸入，省去重複的表格處理，不改幾何與 key，也不放寬選路適用範圍。

## 留下的線索

多段、多 track 與帶 flux waveform 的 timeline 不在這筆速度證據內。要確認其他場景受益，先核對它是否有同形的 DC 續接。
