---
date: 2026-12-15
status: adopted
commit: e757102686d0f9ce1daaae25a0e16d18e1eb3f75
modules:
  - lib/zcu_tools/simulate/adc
discussion: none
superseded_by: null
---

# ADC raw 路徑的 Numba 磁碟快取

**讀者：** framework-dev、agent。區別 ADC 首跑編譯成本與新程序載入快取後的成本。

## 核心思路

在 `simulate.adc._integrated_paths` 啟用 Numba 磁碟快取。沿用 [simulate 的 Numba namespace](../../lib/zcu_tools/simulate/README.md#numba-machine-code-cache)，存已編譯的機器碼，不存 model、memo 或抽樣結果。

## 實測

同一台 Colab CPU High-RAM 比較 `6a3cae3d6` → `0408bf013`。[FTF manifest](../../tools/data/experiment_wall_time/case-inputs.json) 的 `readout_chain_t1`，31 點、seed 123、單 worker，兩版分別在空磁碟快取及保留快取的新程序各跑一次完整 Run。Numba profiler 記 ADC 編譯 self CPU 秒數與呼叫量：

| 版本 | 空磁碟快取 | 新程序，磁碟暖快取 |
| --- | ---: | ---: |
| `6a3cae3d6` | 9.216862 s，8 次 | 8.371856 s，8 次 |
| `0408bf013` | 17.555470 s，19 次 | 0.000000 s，0 次 |

候選新程序確認載入 11 筆 raw dispatcher 機器碼。上述數字不含機器碼載入，亦不當作熱 Run 的速度證據。空快取候選的編譯時間包含新快路的 dispatcher，不能把它和基準的差全歸因於啟用快取。

## 為何採用

同一配置啟動新程序不必再做 ADC JIT。首次執行仍須建快取。

## 留下的線索

零 ADC JIT 只在這次相同 namespace、機器與輸入獲證；版本、CPU 或 signature 改變後須重新量測。
