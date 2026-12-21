---
date: 2026-11-16
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - 2026-11-16-shared-simulator-measurement.md
  - ../../tools/simulator_measurement.py
  - ../../tools/paired_benchmark.py
basis:
  repo_commit: c82f24522e8009defb7567a17abffe677a85821e
  external_sources:
    - Python time documentation, CPython v3.13.11, accessed 2026-11-17
    - CPython Modules/timemodule.c, v3.13.11, accessed 2026-11-17
    - Microsoft GetProcessTimes documentation, accessed 2026-11-17
---

# 樣本允許零秒，成對比值要求正總和

## 結論

設計者讓計時樣本接受有限非負的 wall 與 process 浮點秒數，原樣保存零。負值、NaN、infinity 在建構時失敗。成對區塊另在取比值前要求兩側總和皆大於零，違反就報 `ValueError`，附區塊序號、clock 與兩側總和。使用者 2026-11-15 說這是流程問題，並說只看設計裁決；這是設計者的取捨，不是新使用者需求，也不記為使用者追認。

## 為什麼分兩層

舊共用 owner 要兩欄嚴格為正，能確保原比值分母為正，但原 Pareto 未檢查這個範圍。兩個公開接縫的測試都用固定零 CPU clock 跑成功。重建共用協定要保留既有計時行為，不能因零樣本讓原本可跑完的量表中止；完全不驗則會把負值或非有限值送入統計和 JSON。也沒有證據應讓 wall 與 process 採不同門檻。

本文 repo 基準是 `c82f24522`。在 11-16 的本機調查中，CPython 3.13.11／Linux 的 `perf_counter` 和 `process_time` 個別回報 1 ns 解析度，分別用 CLOCK_MONOTONIC 與 CLOCK_PROCESS_CPUTIME_ID。當時 `perf_counter` 讀值約 `1.59e4` 秒，浮點相鄰值間距約 `1.8e-12` 秒；假設讀到 `1e7` 秒則約 `1.9e-9` 秒。這是時計資訊與精度比較，不是零值頻率量測。改整數奈秒也不保證 clock 本身更常前進。全面換單位要改持久 matrix、摘要格式及比較運算；只在 owner 讀奈秒再換秒能保留格式，但仍要改 clock 注入介面，精度收益低於當時解析度。

[Python time 文件](https://github.com/python/cpython/blob/v3.13.11/Doc/library/time.rst) 說明兩個時計只取讀值差，process CPU 時間不含 sleep。[CPython 的 Windows CPU 取時實作](https://github.com/python/cpython/blob/v3.13.11/Modules/timemodule.c) 用 GetProcessTimes；[Microsoft 的契約](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getprocesstimes) 列 100 ns 單位，也說明多核累計可以超過 wall。當時未證實 Windows CPU clock 的實際更新粒度，文件的單位不能證明它。這次的方案不依賴 Windows 的實際更新粒度，也沒有用零值機率或 process ≤ wall 作判斷，也沒有把物理輸入的正 duration 規則套到時計差。

## 哪些判定在意零

原 matrix 與 median 可以保存零。當時 dominance 比 median 的 0.9 倍，slow 看首筆 wall 是否超過 60 秒，固定組報表以預設路由的 median 除以固定 family 組的 median；後者不正時顯示 `undefined`，只供顯示，不作判定。這些行為沒有要求 owner 拒絕單筆零。

成對統計不同。Baseline 總和零不能除，candidate 總和零又會得到可誤讀為免費執行的比值，誤導 median、IQR、telemetry 裁定及讀者對版本退化的判讀。本案沒有替成對工具另加退化門檻。補 epsilon、重取、丟區塊、填零或以不可用項繼續，都會改變估計方式。將比值標成不可用也要改每區塊輸出一個比值的契約。當時選擇明確失敗，而不是讓顯示缺值充當判定值。

若兩 family 都讀成零，可能被判等；零對一 tick 也可能被判支配。樣本 owner 不保證解析度以下的速度結論。當時 [family 去留](2026-11-13-family-dominance-within-tolerance.md) 仍看超過 10% 與刪除前的人工審閱，不交給 clock owner 補救。

## 依據

[共用計時的用法](../../tools/simulation-benchmark.md#shared-simulator-measurement) 與 [成對區塊比值、校準與輸出契約](../../tools/simulation-benchmark.md#paired-engine-benchmark) 分別說明樣本與比值；實作接縫是 [`Sample` 所在的共用模組](../../tools/simulator_measurement.py) 和 [`summarize_blocks`](../../tools/paired_benchmark.py)。[依判定用途查核](../code-quality.md#依判定用途決定查核與記錄)提供分層理由，並未裁定嚴格正值本身違反先例。各層分工和 family 去留分別見 [ADR-0096〈凍結數值輸入與參考解交接〉](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)與 [ADR-0096〈Family 去留：合格只比耗時〉](../adr/0096-simulation-validation.md#family-去留合格只比耗時)。原本機調查、提案與挑戰工作檔未入庫；上列外部來源 11-17 重讀。
