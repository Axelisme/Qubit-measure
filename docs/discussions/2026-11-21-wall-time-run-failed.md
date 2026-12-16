---
date: 2026-11-21
status: active
superseded_by: null
related:
  - ../adr/0066-operation-lifecycle.md
  - ../adr/0078-evolution-module-boundary.md
  - ../../tools/README.md
  - 2026-11-21-experiment-run-wall-time.md
basis:
  repo_commit: ce116aa67f8f517aad184d3bc46062f73135b6f3
  external_sources: none
---

# 牆鐘工具把 Run 失敗記成單列

## 結論

2026-11-21，designer 代裁：Controller 若明確回報 Run 已失敗，先寫 `run_failed`；Controller 沒有活動操作才派送下一列。這列是已判定的失敗，不是成功計時。量測工具、環境或它的 journal 出錯須快失敗，不能轉成 `run_failed`。若 Controller 因自己的錯誤（如 acquired ledger 寫入失敗）已回 `failed`，工具照收，不重判原因。

## 為什麼不讓一列中斷整批

當時 `mux/amp_rabi` 與 `singleshot/len_rabi` 各撞到模擬 upload buffer 上限，分別為 4096、8192 samples。舊工具把失敗拋成工具錯誤，既不留該 adapter 的結果，也不派送後續 adapter。只看批次錯誤，分不出是 Run 失敗還是量測工具故障。原診斷未入庫。

Controller 在發佈終態前先 settle handle，量測工具從已 settle 的 handle 取錯誤類型與訊息，另記可追查路徑、派送起點與收到失敗事件的時刻，不必猜失敗是模擬器能力、表單或程式缺陷，也不替它填 Run 秒數。若已 idle，停掉同家族沒必要；若未 idle，後續列沒有派送，記 `not_run`。這沿用 [ADR-0066〈取消與互動〉](../adr/0066-operation-lifecycle.md#取消與互動) 的 Run owner，仍只是 [ADR-0096〈模擬器的測試與量測分層，不做 e2e〉](../adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e) 的量測例外，不新增精度 gate。

## 報表如何使用失敗列

同 commit、同輸入的 `run_failed` 當時可留用，因為失敗就是上次觀察的終態；不自動重試，想重量就明確選該列。續跑和逐列落盤沿用舊工具；本次新增的是可留用的失敗列。報表完成只表示每個所選列都已判定，逾時也可能已判定，不表示每個 Run 都觀察到成功終態。報表另列 `run_failed` 診斷供維護者分流；有 `incomplete` 或 `not_run` 則是未判定，不等於工具拋例外。各種情況的 exit status 與續跑用法見 [Tools README〈實驗 Run 牆鐘〉](../../tools/README.md#實驗-run-牆鐘)。

[Run service](../../lib/zcu_tools/gui/app/measure/services/run.py) 是終態發布的實作入口；[牆鐘工具的原始討論](2026-11-21-experiment-run-wall-time.md) 記為什麼把完整 Run 留作觀察。
