---
date: 2026-11-17
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../../tools/inspect_simulator_capture.py
  - ../../lib/zcu_tools/simulate/evolution/_capture.py
basis:
  repo_commit: 880785b3e72d2fda62f8e314a210b5b0f66495fe
  external: []
---

# Capture 的唯讀體檢與 typed metadata

## 結論

2026-11-17 的體檢設計只讀 frozen manifest 與 telemetry JSONL，保留原次 evolve 逐輪路由。它依 `capture_file` 對回 acquire，條件有差異只加標記，不重跑 guard、Engine 或參考解。原 capture 沒有獨立數值參考，因此誤差報「未提供」，不把 guard 接受當成誤差證明。本文沒有記裁定者。

## 為何在 evolution 驗 metadata

通用 `FrozenRecord.metadata` 是 opaque object。工具自己宣告 schema 會有兩個欄位擁有者；只有 cast 則無法攔錯型別、漏欄位或多餘欄位。改通用 codec 也未採用，它還得容納別種 metadata。當時工具先以 `read_frozen_manifest` 打開[通用容器](../../lib/zcu_tools/simulate/evolution/frozen.py)，再呼叫 evolution 公開的 `read_capture_metadata`，以既有 `CaptureMetadata` TypedDict 與模組層 `TypeAdapter` 驗 JSON 形狀。非 dict、錯型別或 Literal、任一層額外 key 與缺 key 均拋原始 `pydantic.ValidationError`，附欄位位置。不供預設或相容層，不驗跨欄位關係，也不重建模型。

[凍結輸入的先例](2026-11-16-frozen-simulator-inputs.md)讓 metadata owner 自行解讀資料；這次 capture schema 就屬於 evolution。依賴方向見 [ADR-0072〈模擬器是封閉的子模塊，模型由使用方聲明〉](../adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)、[ADR-0078〈黑盒邊界是 simulate.evolution〉](../adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)、[ADR-0097〈Debug 接線〉](../adr/0097-simulation-environment.md#debug-接線)及 [ADR-0096〈凍結數值輸入與參考解交接〉](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)。

## 如何對回實錄

一次 acquire 可有多次 evolve，兩種 `complete` 不互相代替：[一次 evolve 的完成旗標](2026-11-17-engine-capture-events.md)只反映該次演化，不代表整次 acquire 正常返回。[發布設計](2026-11-17-capture-publication.md)已留下 manifest 檔名，所以當時只按 basename 找 telemetry。找不到同行就不列 wall、不猜原因；重名多行則指出該檔名並報錯。路徑、family 或時間相近都不足以認定是同次 acquire。

五個可省略的 CLI 選項比較 budget、families、source identity 與兩個版本，未明示的條件沿用實錄。差異雖標成「新條件下重新評估」，工具只標出條件改變，沒有在新條件下執行；下方仍是舊路由，不新增跨 evolve 或跨檔的對應。[逐輪事件的設計](2026-11-17-engine-capture-events.md)說明 caller 延後、worker 解決與 prefix 採用者為何分開；工具只引用代表 batch 的 prefix run，不算第二次執行。重跑會得到另一輪決定，故工具不載入 simulator、program、tests 或 reference solver，也不讀數值 cache。原檔沒有 guard 數值證書，報告不能推測數值拒絕原因。若後來要補資料，當時記錄的方向是由欄位 owner 先定契約，不由報告端推測。

基準是 `880785b3e`。現行參數與輸出見[體檢工具](../../tools/simulation-run.md#simulator-capture-inspection)；舊檔如何處理缺少的計數，見 [12-08 guard 計數格式](../storage-format-history/2026-12-08-simulator-debug-routing-guards.md)。
