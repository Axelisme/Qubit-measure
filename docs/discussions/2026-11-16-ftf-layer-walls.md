---
date: 2026-11-16
status: active
superseded_by: null
related:
  - ../../lib/zcu_tools/simulators/ftf/environment/README.md
  - ../../lib/zcu_tools/simulators/README.md
  - ../adr/0078-evolution-module-boundary.md
basis:
  repo: 21810d02064a09ca58140c6b8fda101690d144d1
---

# FTF acquire 的演化與讀出 wall

## 結論

2026-11-16，FTF 改在呼叫當時的 `Engine.evolve` 和 ADC／讀出時分開計牆鐘。一次 acquire 的各 round、腔記憶 spans 與 projective continuations 都累加到同一對計數。每段用 finally 保留拋錯前的時間；當時沒進入的段填 `0.0`，其中失敗列的填法[後由 11-22 裁定接替](2026-11-16-acquire-wall-analysis.md#2026-11-22-的接替裁定)。

## 為什麼不圈整個函式

先前只有總 wall、編譯 wall 與各 family 的 CPU 時間。後者不含 ADC，總 wall 則無法拆開演化與讀出。腔記憶及 projective readout 會在兩次 Engine 呼叫之間解腔場；量整個 `evolve_plans` 會把讀出當演化，圈整個 preparation 又會加上規劃。

`FTFAcquire` 原已掌握 round 的生命週期，改由它持有這次新增的兩個加總值。`CavityEvolutionOptions` 原已把 continuation 控制傳到每個 span。沿用兩者，不加 collector、environment 基類或鏡像結果。Options 傳兩個計時作用域，預設不觀察；runtime、cavity 各圈自己負責的數值工作，不將同一工作巢狀計入兩段。這沒改 solver、抽樣流或 reuse 判斷。Preparation 與 pacing 留在總 wall 的餘數，acquire 後才要求的 raw 不回寫。

[ADR-0078〈黑盒邊界是 simulate.evolution〉](../adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)說明為何環境在 Engine 與 ADC 接縫觀察，不進 dispatch 或 family。當時仍由 binding 的 [`AcquireOutcome`](2026-11-16-acquire-outcome-scope.md)提供 `complete` 和 `compile_wall_s`，environment 只投影到[共用 writer 的每 acquire 一行及 I/O 隔離](2026-11-16-shared-acquire-telemetry.md)，沒有新增寫檔路徑。

## 當時的驗收

當時用 `c4bce357e` 的 `tests/simulators/ftf/environment/test_routing_telemetry.py`，從公開 acquire/binding 查看 JSONL，讓 Engine 與 ADC observer 委派真實小模型，合成時鐘只在公開工作完成或拋錯時前進。這驗證加總和段歸屬，未設真實耗時或速度門檻。其他 environment 的接線、共通型別收緊、analyzer 或增欄均不在此改動。

設計依據為 `21810d020` 和已核准但未入庫的分層計時規格。不要直接把兩代欄位秒數相比；[現行 FTF routing telemetry](../../lib/zcu_tools/simulators/ftf/environment/README.md#routing-telemetry)另列 pilot 與重用的範圍，[共用 telemetry 說明](../../lib/zcu_tools/simulators/README.md#acquire-telemetry)有未進入的填值與延後 raw 另補列的契約。
