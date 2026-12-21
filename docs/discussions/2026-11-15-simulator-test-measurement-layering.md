---
date: 2026-11-15
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - 2026-11-16-frozen-simulator-inputs.md
  - 2026-11-16-paired-engine-timing.md
  - 2026-11-21-experiment-run-wall-time.md
  - ../../tools/README.md
  - ../../tests/README.md
basis:
  repo_commit: c82f24522e8009defb7567a17abffe677a85821e
  external_sources: none
---

# 模擬器測試與量測的分層

## 結論

2026-11-15，使用者要求前端和後端分開驗、kernel 和 dispatch 也分開驗。當時採用的分層另有序列和 environment。原入庫的 program → acquire benchmark 和成對計時的 acquire adapter 退休，後端比較改量 `Engine.evolve`。使用者選擇保留用手寫多段 `TimelineBatch` 驗序列的那一層；只有各層都重現不了的問題，才允許跑一次端到端（e2e）定位，不把腳本入庫或當驗收門檻。

退休的是混合多層的模擬器 benchmark，不是禁止操作者跑完整 Run 診斷或確認速度。整實驗 Run 量表後來[另案入庫作診斷](2026-11-21-experiment-run-wall-time.md)，不當測試或 gate。該案的原牆鐘指標另[改為模擬核心耗時](2026-11-21-simulator-core-time.md)。[ADR-0096〈模擬器的測試與量測分層，不做 e2e〉](../adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)保存現行分層和整實驗量測例外。

## 為什麼要量多段序列

舊成對工具準備從 program 量到 acquire，差異同時包含前端編譯、演化和 I/Q 讀出。只記總耗時無法分辨差異來自哪層；工具也跟著測試案例改，難以固定比較輸入。在調查時的 `c82f24522`，舊 `benchmark_simulator.py` 有 307 行、工作負載 556 行。Family 工具七檔共 4,443 行，其中五檔 import tests 的 oracle 或案例表；oracle 兩檔共 591 行。這是當時的程式規模，不是執行時間；本文沒有記逐檔計數。

只留 kernel 數值測試和 dispatch 選路，會少掉整條序列的最終 density 誤差，也無法判斷整體有沒有變慢。把誤差全交給 pytest、工具只量耗時，又不能在同一張表比較兩者。使用者選擇在後端加序列層，保留先前對最終精度和整體不能變慢的要求。本文沒有另定「整體不能變慢」的判準或容許波動。手寫多段 batch 要重新宣告固定控制，但不需啟動 program 或讀出；[family 去留討論](2026-11-13-family-dominance-within-tolerance.md)說明為何不能用單段結果取代同型態長序列的證據。原 acquire adapter 只是供參考的設計，不是已成立的分層例外。

## 固定輸入，不共用參考 solver

固定場景可以重複最核心的 pulse 序列，不依賴可變的 lab；工具自持輸入的邊界見 [ADR-0072〈使用者空間的依賴原則〉](../adr/0072-module-boundaries.md#使用者空間的依賴原則)。當時沒有把獨立參考 solver 搬進 `simulate`，避免讓參考解和 production 演化失去獨立性。[凍結數值的討論](2026-11-16-frozen-simulator-inputs.md)記下 solver 留在 tests、用數值 codec 交接的取捨，原入庫方案後由[〈原容器與後續遷移〉](2026-11-16-frozen-simulator-inputs.md#原容器與後續遷移)改寫，後續搬遷見同節。凍結 I/O 沒有封閉整個 `simulate`，模型宣告、邊界型別和 import contracts 仍是其他工作。

## 依據

[成對計時的討論](2026-11-16-paired-engine-timing.md)記錄如何比較兩個實作；測試文件分列[後端精度矩陣](../../tests/simulation.md#evolution-精度矩陣)和 [FTF environment 的注入測試](../../tests/simulation.md#ftf-numeric-and-acquisition-tests)；[成對後端計時工具](../../tools/simulation-benchmark.md#paired-engine-benchmark)說明現行入口與計時模式。Dispatch 查詢的唯讀 history 及 Floquet guard 用到的資訊，見 [ADR-0078〈黑盒邊界是 simulate.evolution〉](../adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)與[〈前置條件、guard 與數值失敗〉](../adr/0078-evolution-module-boundary.md#前置條件guard-與數值失敗)。原始調查與方案比較工作檔未入庫。
