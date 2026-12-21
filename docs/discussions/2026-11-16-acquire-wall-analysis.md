---
date: 2026-11-16
status: active
superseded_by: null
related:
  - 2026-11-22-stale-measured-numbers.md
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../../lib/zcu_tools/simulators/README.md
  - ../../tools/README.md
basis:
  repo: b3c479d2694adf317ce3c6f79ec8d42f87b6349f
  external: none
---

# Acquire wall 的分組與未量測資料

## 結論

2026-11-16，報表採用 `wall_by_complete`，只按行內 `complete` 分組，不從檔名或 family 推測模擬器。當時三個 environment 都已接上計時，把共用的三段型別收緊為 `float`，未進入填 `0.0`。11-22 使用者[接替了失敗列補零的規則](#2026-11-22-的接替裁定)，未改分組。

## 為什麼按正常返回分組

原 analyzer 只讀各 family 的 CPU 時間，看不出一次 acquire 花多少牆鐘時間在編譯、演化、讀出及三段以外的工作。舊行有的沒三段欄位，過渡行也可能填 null。若把缺值當零，三段都未量測時會把整筆 acquire wall 算進餘數，讓 preparation 或 pacing 看起來更慢。

合成一組會混合正常返回和拋錯前的部分工作。按模擬器拆分則需要增設身分欄位；三個 environment 當時預設共寫 project root 的 `.sim_telemetry`，family、檔名和 backend version 都不是來源身分。這次收緊三個階段欄位的型別，但未增添[當時 producer 的八個欄位](2026-11-16-shared-acquire-telemetry.md)。要分開分析，可讓各 environment 各寫一個目錄，分開跑 analyzer；傳多個目錄仍合成一份結果，不能事後拆原共用目錄。

`complete=true` 表示正常返回，包含 Stop 後的 partial 結果；false 是拋錯，缺欄位或 null 是 unknown。[Binding 的作用域](2026-11-16-acquire-outcome-scope.md)說明為何不按 rounds 推測。

## 哪些列納入耗時

只有 `wall_s`、編譯、演化和讀出四值都是 JSON 數字才計耗時，unknown 也可有完整量測。每個實際出現的組列納入和排除筆數，跨組相加等於 records。缺值的有效行仍計入 family；有值卻是錯型別的行警告檔名和行號並記 skipped，連 family 也不計。不把字串或布林轉成秒數，也不把數字轉成 complete，不增格式版本或 legacy adapter。

共用 writer 維持共通型別，不在 child TypedDict 重宣告。Analyzer 留在 tools，只讀 JSONL，不 import runtime；family CPU 與成本採用 Engine 公開診斷。模組責任見 [ADR-0072〈模組定位〉](../adr/0072-module-boundaries.md#模組定位)和 [ADR-0078〈黑盒邊界是 simulate.evolution〉](../adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)。當時未加 capture 或重播，公開測試從同一 process 的 [analyzer `main(argv)`](../../tests/tools/test_analyze_routing_telemetry.py) 檢查合成 JSONL 的輸出和壞行警告。依據是 `b3c479d26` 的 producer、writer 和 analyzer；原工作裁決未入庫。

## 2026-11-22 的接替裁定

`complete=false` 的列若尚未走到某階段，改寫 `null`。正常返回未進入的階段及實測零仍寫 `0.0`。[過時實測數字的討論](2026-11-22-stale-measured-numbers.md)記為何失敗列不能用零代替未量。現行欄位見 [acquire telemetry](../../lib/zcu_tools/simulators/README.md#acquire-telemetry)，報表用法見 [routing telemetry analysis](../../tools/simulation-run.md#routing-telemetry-analysis)。
