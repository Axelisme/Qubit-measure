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

2026-12-06，使用者同意將舊 Fluxdep 頻譜集合的轉換程式和 CLI 一起搬到 `migrations/`，不保留舊腳本作轉接。搬遷後的測試（`c8cde6520:tests/migrations/test_upgrade_spectrums.py`）以合成檔案呼叫同一個 `main(argv)`。當時 Fluxdep app 只接受 v2，拒絕舊檔時改指向 `python -m migrations.upgrade_spectrums`；現在接受的版本見 [Fluxdep〈分析工作檔〉](../../lib/zcu_tools/gui/app/fluxdep/README.md#分析工作檔)。

## 為什麼連入口一起搬

當時 `tests/scripts/test_upgrade_spectrums.py` 從 `scripts/upgrade_spectrums.py` 匯入 CLI 的 `main`；刪掉該目錄，pytest 就收集不了這批測試。使用者指出，移除使用者腳本不應影響測試。這符合 [ADR-0072〈分層〉](../adr/0072-module-boundaries.md#分層)，不必另加限制。

只抽出轉換函式也能解除測試依賴，但會留下一支只為舊格式存在的腳本，退役時還要另外清理。整支搬遷讓 CLI、轉換和測試同進退，代價是操作員從 `python scripts/upgrade_spectrums.py` 換到新指令。保留舊路徑作 shim 也遭否決：轉接沒有獨立職責，只多出一個退役時要清掉的入口。[Lab 依賴討論](2026-11-14-lab-dependency-boundary.md)提供離線工具可直接依賴資料 owner 的先例。這支工具匯入的是 `zcu_tools.analysis.fluxdep.io` 的 v2 reader，並未直接依賴 lab。這次沿用 [ADR-0063 的離線遷移分工](../adr/0063-persistence-ownership.md#失敗路徑與遷移邊界)：轉換交離線工具，v2 reader 只驗證轉換結果，自身不認舊格式。

## 查證與後續

舊指令和測試依賴可由 frontmatter 的 commit 核對；原始討論與調查未入庫。[格式歷程的升級段落](../storage-format-history/fluxdep-spectrums-v2.md#明確升級)記錄新指令與還原方式。這次沒有決定何時退役轉換器。
