---
date: 2026-11-14
status: active
superseded_by: null
related:
  - ../adr/0096-simulation-validation.md
  - ../adr/0072-module-boundaries.md
  - ../adr/0068-remote-transport.md
  - ../../.importlinter
  - ../../tools/README.md
basis:
  repo_commit: 872f4e53f765850b0b047ca8e6108d0d0c066973
  external_sources: none
---

# Lab 依賴只經 assembly 入口

## 結論

2026-11-14，使用者選擇保留直接 Python import，但讓 GUI、MCP 組合根和開發工具對 lab 的直接依賴限於 `zcu_lab.assembly`。離線遷移保留直接 import 實驗和元件的例外。這沒有讓刪除 lab 後的原組合根照常啟動；這次將 `zcu_lab/` 的使用者空間定位延伸到 `scripts/`。[ADR-0072 的使用者空間邊界](../adr/0072-module-boundaries.md#使用者空間的依賴原則)記下例外，[`lab-assembly-only`](../../.importlinter)把直接依賴範圍寫成 contract。

## 為什麼只保留一個直接入口

最初只打算在 tools README 說明固定量表場景不依賴 lab。使用者原本希望刪除 `zcu_lab/` 後 repo 仍能正常運作，也希望 lab 能自行安排結構，因此改選 ADR。MCP 又確實要取得實驗宣告，使用者不願為增加 discovery 和註冊邏輯多寫一套程式。

比較過讓入口直接呼叫既有的 `zcu_lab.assembly.lab_definitions()`、在腳本或設定檔填 `zcu_lab.assembly:lab_definitions`、以及用 Python entry point 註冊。直接 import 選定的 assembly 不需要新機制，也讓 lab 自行安排入口後的布局。位置字串只搬走依賴名稱，刪 lab 後還要改設定；entry point 則得新增發現與註冊。使用者採直接 import，不是完全解耦。[ADR-0068〈分層與連線〉](../adr/0068-remote-transport.md#分層與連線)所述組合根注入責任沒有移走。

使用者也同意讓 migrations 直接 import 舊資料所屬實驗與元件。改經 assembly 需要擴充 `LabDefinitions` 後再改 importer，仍不能消除遷移工具對來源格式的知識。

## 固定 benchmark 為什麼不同

2026-11-12，使用者選擇讓固定 optimizer benchmark 自帶挑選過的核心 pulse 序列，不 import 整個實驗。使用者寧可重複這段序列，也要讓量表讀得出自己在跑什麼。這不要求開發工具都複製 lab 宣告。[固定場景工具說明](../../tools/simulation-benchmark.md#fixed-scenarios-companions-and-reference-cache)可查場景與參考資料；[完整 Run 的計時入口](../../tools/simulation-run.md#實驗-run-牆鐘)是另一種工具。分層整理的入口是 [ADR-0096](../adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)的〈模擬器的測試與量測分層，不做 e2e〉；兩種工具的 lab 依賴則在 [ADR-0072 的使用者空間邊界](../adr/0072-module-boundaries.md#使用者空間的依賴原則)。

## 落地範圍

調查確認需要 lab 的 GUI、MCP 入口與品質工具已只直接 import assembly，新增 contract 就能核對，不必改產品程式，也沒有改既有 `ignore_imports`。當時把 `tests/scripts/` 匯入腳本 `main` 列為債務，沒有順便清掉。要讓所有既有入口在刪 lab 後仍能啟動，還要決定 lab 選擇與發現機制，不在這次範圍。原始工作檔未入庫；frontmatter 記下當時的 repo 基準。
