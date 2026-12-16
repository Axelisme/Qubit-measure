---
date: 2026-11-16
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../../lib/zcu_tools/simulators/README.md
basis:
  repo: 21810d02064a09ca58140c6b8fda101690d144d1
  external: none
---

# Single 與 six 的 acquire telemetry

## 結論

Single 與 six 原本沒有 acquire telemetry。2026-11-16，兩者接上共用 `RoutingTelemetry`，每次通過 admission 的 acquire 寫一行，不按 Engine 呼叫或 source 寫。Single 的 projective readout 可能多次演化；six 可把同一 request 分到多個 source 和 routed group。若逐次寫，同一次 acquire 會有多行，前幾行也看不出後段失敗。

## 在哪裡累計

兩個環境各自持有計數，不加 collector、Protocol 或 environment 基類。當時 source 在 admission 將累計值歸零，Engine 呼叫用 finally 加入 wall，即使拋錯也保留所花時間。Projective runner 留下已完成的 span 診斷，後段 continuation 失敗仍能交給 source。ADC preparation 與取樣另計讀出；延後才做的 raw materialization 不入該行。Six 聚合所有 source、routed group 與 projective span 才寫一次。

這次只讀 Engine 公開的 `PathDiagnostics`。完整 preparation 若重用，呼叫公開的 `for_reuse` 取得該次零 CPU 的診斷，不把原求解成本再算一次。現行[路由診斷的重用欄位](../../lib/zcu_tools/simulate/evolution/README.md#routing-telemetry)可核對零 CPU 的意義；[ADR-0078〈黑盒邊界是 simulate.evolution〉](../adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)記接口由誰擁有。

## 怎樣分辨失敗

兩者直接讀 `AcquireOutcome.compile_wall_s` 和 `complete`。數值拋錯為 false，正常返回的 partial Stop 為 true；environment 不用 round 數重判。[Binding 的決定](2026-11-16-acquire-outcome-scope.md)說明判定範圍。[共用 writer 的取捨](2026-11-16-shared-acquire-telemetry.md)則說明八欄、檔案上限與 I/O 警告為何共用，不在 child summary 重宣告。

這次兩者都填 float，當時未進入的段填 `0.0`，共通型別仍允許其他呼叫端過渡用 null。[後續報表討論](2026-11-16-acquire-wall-analysis.md)記型別收緊、分析與失敗列的補零規則如何接替。共用 `TelemetrySettings` 預設開啟，開關只控制 JSONL，當時每次 single/six evolve 仍開 Engine 診斷。

依據是 `21810d020`；原任務規劃未入庫。現行共通設定見 [simulators acquire telemetry](../../lib/zcu_tools/simulators/README.md#acquire-telemetry)。個別環境的讀出與計時責任見 [single acquire telemetry](../../lib/zcu_tools/simulators/single_fluxonium/environment/README.md#acquire-telemetry)及 [six acquire telemetry](../../lib/zcu_tools/simulators/six_fluxonium/environment/README.md#acquire-telemetry)。Writer 的模組歸屬見 [ADR-0072〈模擬器是封閉的子模塊，模型由使用方聲明〉](../adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)。
