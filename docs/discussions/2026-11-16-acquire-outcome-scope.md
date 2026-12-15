---
date: 2026-11-16
status: active
superseded_by: null
related:
  - ../adr/0083-program-macros-and-timelines.md
  - ../../lib/zcu_tools/program/v2/simulation/README.md
basis:
  repo: 1b1db6c13d4538be1f14ff7f8651c5f4eeb56320
---

# Acquire outcome 的作用域與編譯交接

## 結論

2026-11-16，設計以 binding 的 `with` 作用域判定一次 acquire 是否正常返回，移除分開呼叫的 begin/end，沒留相容入口。Mixin 只在 request builder 周圍量編譯時間，request release 與 active 清理仍在 acquire 本體內。Environment 收同一個 frozen `AcquireOutcome`，不另定結果型別。

## 為什麼由 binding 判定

原先分開的 begin/end 不傳達 acquire 是否正常返回。設計須分別處理編譯、執行和清理的拋錯，並保留 builder 拋錯前的時間。任何一段拋錯時，`complete` 都只表示沒正常返回，不編碼失敗階段。若由 program 傳旗標給 end，builder、round loop 和 cleanup 都得各自決定成敗。在 end 查外層的例外狀態也不行，因為 caller 的 `except` 裡可以正常完成另一筆 acquire。Binding 原已管理 admission 和 round 輸入，`with` 本體可直接判斷這次呼叫，這些責任本來就在 binding，不引入 handle、Protocol、collector 或 environment 基類。

`complete` 當時表示正常返回，不表示預定 rounds 全部完成，所以 Stop 返回部分資料也可為 true。Observer 的一般 `Exception` 每個 binding 只警告一次，不改回傳或遮蓋原錯；`BaseException` 沿既有方式外傳，保留原錯 context。Program 不 import writer，由 environment 將 outcome 投影到既有 summary。

## 編譯只量 builder

不把 install 或執行算成編譯。產物仍由 compiler 擁有，不把 compile lifecycle 移進 simulation。[ADR-0083〈Compiled snapshot 與 simulation 入口〉](../adr/0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)與 [ADR-0066〈取消與互動〉](../adr/0066-operation-lifecycle.md#取消與互動)分別說明編譯責任與 GUI Run 的 Stop 邊界；後者不是 simulation outcome 的欄位定義。

當時 FTF summary 的演化及讀出欄仍填未量測。之後的 [FTF 分層計時](2026-11-16-ftf-layer-walls.md)和 [single／six 聚合](2026-11-16-single-six-acquire-telemetry.md)才接上這兩段，並沿用 binding 的 outcome。原核准工作規格未入庫；repo 依據為 `1b1db6c13`。查未進 builder 的填值、admission 失敗不送 outcome 與例外邊界，見 [Program simulation README](../../lib/zcu_tools/program/v2/simulation/README.md)。較早的 mixin 接線背景見[ADR-0083〈Compiled snapshot 與 simulation 入口〉](../adr/0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)。
