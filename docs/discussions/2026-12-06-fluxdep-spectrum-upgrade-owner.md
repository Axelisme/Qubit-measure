---
date: 2026-12-06
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0063-persistence-ownership.md
  - ../../migrations/README.md
  - ../storage-format-history/fluxdep-spectrums-v2.md
basis:
  repo_commit: 1f9f04801d9675b131ece68c0a89158ba9302f3b
  external_sources: none
---

# 舊 Fluxdep 頻譜升級移到 migrations

## 結論

使用者同意把舊 Fluxdep spectrum collection 的轉換和 CLI 一起移到 `migrations/`。新指令是 `python -m migrations.upgrade_spectrums`，取代原本從 `scripts/` 執行的 CLI。測試從同一個 `main(argv)` 入口使用合成檔案。Runtime 沒有新增舊版讀取路徑，只更新拒絕時的指令。

## 問題

舊測試從使用者的 `scripts/` 匯入 CLI 的 `main`。刪掉 `scripts/` 就無法收集這批測試。使用者說：「我應該要規定，測試不可以依賴與scripts，如果我把scripts刪了不會影響測試」。這項限制已在 [ADR-0072〈分層〉](../adr/0072-module-boundaries.md#分層)，不需要新增規則。

## 考慮過的選項與比較

只抽離轉換邏輯，可以讓測試改匯入離線模組，操作員也可以沿用原 CLI。但這會讓 `scripts/` 留下一支只為舊格式存在的入口。整支搬入 `migrations/`，則能讓轉換、入口和測試都隨遷移工具退役，只需要切換一次指令。

[Lab 依賴邊界的先例](2026-11-14-lab-dependency-boundary.md)允許離線遷移直接依賴資料所屬的模組，並將 `scripts/` 視為使用者空間。這次沿用該分工。頻譜升級用 v2 reader 驗證結果；reader 不知道如何轉換舊檔，符合 [ADR-0063〈失敗、路徑與遷移邊界〉](../adr/0063-persistence-ownership.md#失敗路徑與遷移邊界)。

## 被否決的選項與理由

不保留舊腳本的 shim。它沒有獨立職責，還得在遷移工具退役時到 `scripts/` 另行清理。發現舊檔時，reader 直接給新指令；操作文件也改用同一指令。

## 留下的問題

這次沒有決定何時退役舊頻譜轉換器。

## 依據

2026-12-06，使用者對整支搬遷答「那就移過去囉」。原始討論及調查工作檔未入庫。舊指令與測試依賴可由 frontmatter 的 repo commit 核對。[格式歷程](../storage-format-history/fluxdep-spectrums-v2.md#明確升級)記錄操作與還原步驟。
