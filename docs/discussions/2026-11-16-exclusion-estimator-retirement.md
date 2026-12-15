---
date: 2026-11-16
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../../tools/README.md
  - ../../tools/family_pareto.py
  - 2026-11-16-family-pareto-cache-only.md
  - 2026-11-16-tools-standardization.md
  - 2026-11-16-shared-simulator-measurement.md
basis:
  repo_commit: c82f24522e8009defb7567a17abffe677a85821e
  external_sources: none
---

# Exclusion estimator 退休

## 結論

設計者決定移除 `guard_sweep_cost.py` 的 `measure_engine_cost`、`EngineCost` 與專用測試，不搬遷、不留相容層。這也移除了 tests 對 `tools.family_pareto` 的反向 import。收窄 guard 或改 family 若要知道實際耗時差，改以成對計時比較改動前後。這不是使用者追認。

## 已交付的一次量測，不必成為長期工具

Estimator 對同一輸入分別量固定 family 與排除 family 的成本。`160301c98` 加入 helper，以完成使用者要求的 guard 邊緣量測；使用者沒要求把 helper 常駐。之後發現它和 Pareto 重做 mode、暖機與時計，遂改向 `measure_family` 委派；`e8192521c` 保留引入反向 import 的版本。

調查只找到一個 caller，`test_exclusion_estimator_preserves_policies_modes_and_observed_paths`。測試驗兩項 policy、三種 mode、每格五筆與路徑，沒有耗時門檻；白名單已有演化模組的測試。Helper 約 100 行，專用測試約 21 行，Pareto 主檔已有 1,291 行。

- 原地保留不能移除反向 import。搬到獨立 tools module 雖能改正依賴，卻要搬遷和補測試約 120 行，還多一個只有專用測試的 module，真 Engine 計時仍需另取授權。Pareto 雖也做編排，併入會讓已有 1,291 行的主檔再增約 100 行，並與計時遷移共改一檔。
- 放進共用計時 owner 會把場景與 policy 編排送進只接 prepared session 的層。另加 `--exclude FAMILY` 是新功能，當時沒找到用途，不等同搬回舊 helper。
- 退休移除約 125 行，不需重新跑真實計時。需要時仍能查 Git。由於 `reference=None` 的量表路徑只服務 estimator，reference 隨之改必填；成對工具經共用計時 owner，不需要這個例外。

沒有 CLI 不是刪除的理由；當時以要入庫的能力是否有現存使用者來判斷。搬移只等場景接縫，不等共用計時 owner，排程和退休相近。作為對照，當時搬到 tools producer 的 [DOP853 專用座標 factory](2026-11-15-single-segment-benchmark-boundary.md) 服務已有的 workload 和凍結座標，且經使用者追認。退休不改白名單或公開 guard；若日後要估整個 family 不可用的成本，當時的建議是用 `Engine(families=...)` 與共用計時寫一次性 script，等兩項工作確實需要這種對照，再按入庫工具的原則設計。

## 依據

當時也沿用使用者先前不保留一次性驗收 runner 的取捨；[工具標準化](2026-11-16-tools-standardization.md#先例與立場)記的是入庫工具要通用，而不是那項 runner 裁決的原文。[`t6` channel 移除](2026-11-15-t6-channel-removal.md) 是因無現存需要而收窄 production 能力的另一案，本篇只刪開發 helper。當時刪除專用測試，不另寫「helper 已消失」的斷言，測試放置見[測試目錄規則](../../tests/README.md#放置新增測試)。[共用模擬計時討論](2026-11-16-shared-simulator-measurement.md)記 reference 必填的遷移；後續正式前後比較的入口和計時條件見[成對計時討論](2026-11-16-paired-engine-timing.md)。現行責任見 [ADR-0096〈凍結數值輸入與參考解交接〉](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)。原調查與獨立挑戰工作檔未入庫。
