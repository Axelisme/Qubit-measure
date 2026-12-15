---
date: 2026-12-15
status: adopted
commit: 0408bf0136a9c8c0507e7f9807354876315736fd
modules:
  - lib/zcu_tools/simulate/adc
  - lib/zcu_tools/simulators/ftf/physics
discussion: none
superseded_by: null
---

# 單 tone 平頂腔場的閉式積分

**讀者：** framework-dev、agent。查閱腔場 miss、hit 與 FTF response 的優化範圍。

## 核心思路

`CavityAverageCache.span` 對合格的平頂單 tone 子段，以兩模閉式積分同時計算二階矩與端點場。驅動期用穩態加衰減項，ringdown 的穩態項為零。其餘輸入走原求解器。ADC 獨自擁有 lossless key、容量和回傳陣列；hit 少建中間資料。FTF 的 `CavityDrive.advance` 重排二階矩收縮並把逐對相減移入編譯迴圈，不另存 response 或建立快取鍵。

## 實測

同一台 Colab CPU High-RAM 比較 `6a3cae3d6` → `0408bf013`。[FTF manifest](../../tools/data/experiment_wall_time/case-inputs.json) 的 `readout_chain_t1` 腔場特徵段有 24 態、2 腔，7.189981 GHz 平頂驅動 2100.03 ns，接 1450.48 ns ringdown。每次 cell 呼叫的牆鐘中位數，miss 7.536 → 1.641 ms，hit 0.159 → 0.090 ms。二階矩、端場及 response 的逐元素最大相對差為 `4.52e-10`。

同機用原 manifest 配對。31 點、seed 123、單 worker，程序內暖機後各量一次完整 Run，讀出分項為 10.188 → 6.287 s，內含腔場及其他讀出工作。另跑一次計數，不納入計時。兩版各有 6,409 次 span hit；其餘 450 次由通用求解改走閉式解，未觀察到 fallback。

## 為何採用

miss 與 hit 都更快，特徵段的誤差低於 `1e-9`。不把 response 另存到 FTF，讓同一 owner 負責數值身分、容量與壽命。

## 留下的線索

這筆只量單 tone 平頂及 ringdown，不能外推到重疊 tones、成形包絡或退化 mode。讀出仍佔候選熱 Run 核心的 48.4%。
