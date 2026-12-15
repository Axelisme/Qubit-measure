---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0084-simulation-integer-time-base.md
  - ../adr/0078-evolution-module-boundary.md
  - 2026-11-21-raw-adc-word-reject.md
basis:
  scan_commit: c15a15706e064009c9f620be92ac6f2948fe6806
  main_base: 2d616c9ef7aed7ac5bfb9f4c3f6fbb6058c3ebd8
  external_sources: none
---

# Program 的模擬邏輯只在 mixin 內

## 結論

2026-11-23，使用者追認 designer 的代裁。這次保留 `SimulationAcquireMixin`。使用者的判準是：如果抽掉 mixin，Program 就不該留下模擬邏輯、參數或型別；docstring 可以說明模擬行為。Lab 不再向 Program 傳模擬專用參數。這次把單輪模擬估時搬進 `program.v2.simulation`，並刪掉 STIRAP 的模擬接線要求。[ADR-0072〈真實 acquire 與模擬邊界〉](../adr/0072-module-boundaries.md#真實-acquire-與模擬邊界)說明實機與模擬取數的分界和如何檢查依賴；[ADR-0084〈模擬 round 時長〉](../adr/0084-simulation-integer-time-base.md#模擬-round-時長)記估時責任與未變更的單輪時長公式。

## 哪兩處超出 mixin

使用者 2026-11-22 懷疑有兩處不符合原則：拿掉 mixin 後，Program 不該留模擬邏輯。以 `c15a15706` 掃描，確認有兩處：

- `program/shot_time.py` 的 `request_round_time_s` 依賴 `simulate.boundary.AcquireRequest`，並由 `zcu_tools.program` 匯出。只有模擬 binding 使用它做 round pacing 和時鐘補時。共用的 `shot_time_s` 則是八個 workflow 使用的 µs 估時入口。
- 三個 STIRAP 實驗（amplitude、delay、detuning）經 `Schedule.run_acquire_summed` 把模擬專用的 `charge_requirements` 接線要求傳給 Program acquire，再經 mixin 與 compiled builder 送入 request。Single-fluxonium 用它核對 generator 是否接到 charge 線路；FTF 和 Six 一收到非空要求就拒絕。要求只供核對，不增加演化所需的脈衝或接線資訊。

## 為什麼移除而不是換地方傳

把 charge 角色放進 metadata 或 pulse tag，可移除 acquire 參數，卻要讓 Program IR 保存穩定的角色，再由 builder 和環境讀回。只猜 pulse 名稱也不可靠。Binding 外掛 hook 可以移除一般 acquire 的參數，但 lab 仍要組專用設定，環境仍要處理。Metadata 要擴大跨層契約；hook 只搬動專用設定的入口，不能消除這份設定。保留現狀則讓模擬細節留在共用估時和取數介面。

代裁選擇從 STIRAP 到 Program acquire、mixin、compiled builder 都刪掉專用參數，request 也移除該欄位。Single-fluxonium 不再替作者判斷線路類型，FTF 和 Six 不再因不支援這項檢查而拒絕；STIRAP 在 FTF 上可以照算，但不保證作者的接線正確。這遵循 [ADR-0078〈模擬器不替使用者擋實驗參數〉](../adr/0078-evolution-module-boundary.md#模擬器不替使用者擋實驗參數)的取捨：合法輸入照算，已知的近似可以警告。[Raw ADC 頻率字的拒收紀錄](2026-11-21-raw-adc-word-reject.md)處理的是另一種情況：raw word 缺少決定物理頻率的資訊，而不是少了一次檢查。

單輪估時只改 owner，不改公式，也不留相容匯出；`shot_time_s` 不搬。新增 import contract 守住 mixin 子包與 Program 其餘模組的分界，不放寬全框架對具體模擬環境的禁令。ADR-0072 原本傳遞接線要求，是 advisor 2026-10-30 代裁；ADR-0084 原本把單輪估時放在 Program 共用模組，由 advisor 2026-10-31 代裁。兩項舊做法沒有覆核記錄。這次依 2026-11-23 授權代裁，使用者同日追認。

## 沒有改的範圍

環境的 generator／ADC 路由驗證及 `SimulationSoc.install_request` 的路由綁定檢查照舊，不是被移除的 charge 線路類型檢查。當時 `zcu_tools.experiment.acquisition.capture_software_provenance` 辨認 `SimulationSoc` 並從 binding 取 `simulation_id` 記 Run 來源，這是 experiment 的 metadata，不是 Program 取數；可在 frontmatter 的掃描 commit 查證，不以現行實作推回當時。Lab 使用 `simulate.fluxonium` 做擬合與 predictor，該套件的[物理模型與求解入口](../../lib/zcu_tools/simulate/fluxonium/README.md)並非模擬取數 runtime。兩者都不在裁定範圍。

掃描筆記與原始對話未入庫。
