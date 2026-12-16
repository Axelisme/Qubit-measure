---
date: 2026-11-17
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../../lib/zcu_tools/simulate/evolution/README.md
  - ../../lib/zcu_tools/simulators/README.md
basis:
  repo_commit: 6b4644765544df7855321ec35930e48a34c1b84f
---

# Capture 的發布與 acquire 關聯

## 結論

2026-11-17 的設計讓三個 environment 在一次 acquire 結束時各自發布該次 buffer，再把成功檔名放進 telemetry 的 `capture_file`。Capture 預設關閉；關閉或發布失敗都沒有檔名。這讓[唯讀體檢工具](2026-11-17-capture-inspection.md)能對回同次 acquire，不用從時間、family 或路徑猜。

## 誰寫檔

[Engine 錄製](2026-11-17-engine-capture-events.md)只把一次次 evolve 加到 caller 持有的 buffer。若由 Engine 寫檔，就會在每次 evolve 決定發布時機，無法保存編譯就失敗、還沒有 evolve 的 acquire。當時選擇 on_end 先呼叫 `simulate.evolution.write_capture(buffer)`，再用結果建立 telemetry summary。空 buffer 仍發布零筆 manifest，因為 `None` 已表示發布失敗。

Writer 產生 UUID 檔名，成功回傳絕對 `Path`；重寫同一 buffer 也不覆蓋舊檔。目錄由當時與 Numba 共用的 simulator cache-root resolver 決定，讓工具用 `capture_directory()` 取得，不再解析目錄。沒有第二套政策，因此不用 writer class、options 或額外 acquire ID，也不把命名與目錄版面散給 caller。沿用同目錄暫存檔加 `os.replace`，避免讀到半份檔；沿用 frozen manifest，沒有另一套 codec。依賴仍由 environment 指向 simulate，不反向依賴環境或 acquire。見 [ADR-0072〈模擬器是封閉的子模塊，模型由使用方聲明〉](../adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)和 [ADR-0097〈Debug 接線〉](../adr/0097-simulation-environment.md#debug-接線)；凍結輸入與參考解的分工見 [ADR-0096](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)。

## 哪些失敗能隔離

Cache override 若空白或不是絕對路徑，照樣拋錯，取 records 的錯誤也不是磁碟故障。寫出的 `OSError` 或 JSON codec 拒絕則警告一次並回 `None`。Warnings-as-errors 不得讓這類診斷改變 acquire 結果；其他例外照拋。`eb095cfcc` 加入 capture writer。該版的三個 environment 都先呼叫 writer，才建立 summary；若 writer 照拋，這次 on_end 就不寫 telemetry。這不同於 writer 隔離磁碟或 codec 失敗後回 `None`。

當時在[原八欄的共用 acquire writer](2026-11-16-shared-acquire-telemetry.md)加入第九個必填欄位，而非 simulator extras，因為三個 environment 共用。Writer 仍明列投影、不改 caller 的 summary；成功才寫 basename。Null 不區別未開啟和失敗，舊行缺欄位也只表示沒有關聯，不轉檔。沿用 binding 在 observer I/O 前結束計時的邊界，見 [Program simulation 的 outcome 契約](../../lib/zcu_tools/program/v2/simulation/README.md)，不事後扣發布秒數。

## 當時的容量門檻

首版不自動限大小、淘汰或截斷，也未改串流。Buffer 隨 evolve 增長，發布還需整份 JSON 和 gzip bytes，刪檔由使用者負責。當時要求正式量 overhead、檔案大小與開關 capture 的峰值 RSS 差；單檔超過 256 MiB 或峰值差超過 2 GiB，就帶量測數字重審上限、截斷或串流。不把小場景結果外推為容量保證，也不用 pytest duration 代替量測。後續量測見 [capture measurements](../../lib/zcu_tools/simulate/evolution/README.md#capture-measurements)。

原始工作檔未入庫，設計起點為 `6b4644765`。查現行 API、路徑和保留政策，見 [capture persistence](../../lib/zcu_tools/simulate/evolution/README.md#capture-persistence)；查啟用方式與 telemetry 關聯，見 [simulators debug capture](../../lib/zcu_tools/simulators/README.md#debug-capture)。
