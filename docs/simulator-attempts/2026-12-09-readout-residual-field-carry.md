---
date: 2026-12-09
status: rejected
commit: 9e3fb5984816a7d025aadaa8fdebc56a14977571
modules:
  - lib/zcu_tools/simulate/adc
  - lib/zcu_tools/simulators
discussion: none
superseded_by: null
---

# 殘留腔場進 IQ 與成本優化

**讀者：** framework-dev、agent。查閱殘場進 IQ 的讀出成本、撤回理由與可分開評估的優化。

## 核心思路

前一讀的終場在兩讀之間自由衰減，下一讀把衰減後的場加進 IQ。Integrated 統計因此不能只按當前讀出狀態計數，必須按前一讀與當前讀的狀態對分成轉移類別。FTF 有 24 個狀態，後續每讀的類別由 24 個增為 24² 個。這次不續接讀出跳躍終態，也不計算殘場對 qubit 的作用。

原 histogram encoder 會將每個 bin 與每個 endpoint 比較，類別增加後成了主要熱點。優化版改用二分搜尋與 prefix sum，保留相同的 bins、indices 和 RNG 次序。優化版先在較小的狀態對表上把殘場 IQ 加到基線，再展開 bins。Integrated 殘場在 ADC 取樣時鐘的捨入誤差受限時用等比和，其餘情況沿用原取樣座標。

殘場實作隨 `9e3fb5984` 進入整合歷史，後來撤回。成本優化 commit `35fd98ddd` 與補上取樣條件說明的 `fbcee9978` 都未入庫。

## 實測

三批都用 FTF [`readout_chain_t1` manifest 列](../../tools/data/experiment_wall_time/case-inputs.json)：31 個等待點、1,000 reps、6 rounds、每 cycle 16 讀，`post_delay` 為 1.45 µs。每批都在同一台 AMD EPYC 7B12 Colab CPU High-RAM VM 內比較，各筆用 1 worker、關閉 pacing、開新 process 並使用冷 Numba／GUI cache。完整 Run 只計 dispatch 到成功終態，不比跨 VM 的絕對秒數。原始量測工作檔未入庫。

| 批次 | 量測 commit（基線 → 候選） | 完整 Run（基線 → 候選） | 候選／基線 | 同版 max/min |
| --- | --- | ---: | ---: | ---: |
| 優化前 A/A/A/B | `258670daa` → `8f0bba50f` | 基線三筆中位數 38.939 s → 候選單筆 57.451 s | 1.475× | 1.024×（三筆基線） |
| 優化後 A/A/A/B | `258670daa` → `35fd98ddd` | 基線三筆中位數 37.593 s → 候選單筆 39.333 s | 1.046× | 1.007×（三筆基線） |
| 優化後 A/B/C 交錯，C/A | `258670daa` → `fbcee9978` | 四筆對四筆的中位數 46.467 s → 48.918 s | 1.053× | 1.263×（各版 max/min 的最大值） |

交錯批次依序跑基線 A `258670daa`、只警告版 B `b5b953bf6`、優化版 C `fbcee9978`，共四輪。判斷優化版成本以這批 C/A 為準。前兩批各只量一筆候選，且都排在三筆基線之後，無法區分版本差與 VM 隨時間的波動。

交錯批次的完整 Run 比值落在該 VM 的同版波動內。最大 max/min 為 1.263×，範圍偏寬，不能據此判定兩版等速。同一列 FTF 輸入、同一批四輪的 readout 階段，C `fbcee9978` 比 A `258670daa` 每輪多 0.532、2.357、1.763、0.585 s。兩版各取四筆 readout 耗時的中位數，相差 1.479 s，約 1.5 s。

## 為何採用或否決

殘場進 IQ 不是主要需求。優化後的 readout 仍每輪變慢，按狀態對統計也會占用 readout chain 的加速空間。此次撤回殘場進 IQ，只保留殘光子警告。每讀仍從真空起算。

## 留下的線索

二分搜尋與 prefix sum 不依賴殘場模型，可用現行 histogram 路徑另行評估成本。若讀出跳躍的終態續接也需要同一組轉移類別，可與殘場一起重審，只付一次類別展開的結構成本。若殘場仍非主要需求，且終態續接不需要這些類別，就不必重試殘場進 IQ。
