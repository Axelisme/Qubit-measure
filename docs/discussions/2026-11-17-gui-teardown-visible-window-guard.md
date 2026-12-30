---
date: 2026-11-17
status: active
superseded_by: null
related:
  - ../../tests/gui-lifecycle.md#gui-可見視窗的-teardown-guard
  - ../../tests/gui/conftest.py
  - ../../tests/test_gui_window_guard.py
  - ../../lib/zcu_tools/gui/widgets/form/README.md
  - ../../lib/zcu_tools/gui/widgets/form/editor.py
basis:
  repo_commit: edf07840c014d7b6736af4a2ca79f30a92ece3e2
  delivery_tree: 9ceabc70a93670bbe809525b13db172d87cc1674
  external_sources: none
---

# GUI teardown 的可見視窗 guard 與 owner 清理

## 結論

2026-11-17，使用者選擇一次清查同類 fixture，並加 guard，讓 teardown 後留下可見 top-level 視窗的測試失敗。Guard 在 fixture finalizer 結束後立即取樣，不先送出 `DeferredDelete`、做 GC 或 drain，也不代關視窗。Fixture 只退休自己建立或明確登記的視窗。[GUI 可見視窗的 teardown guard](../../tests/gui-lifecycle.md#gui-可見視窗的-teardown-guard)寫現行的報告和清理分工。

原授權只含測試與測試基礎設施；若 guard 揭露產品殘留，另行裁定。本次唯一核可的產品修正是 [FormEditor](../../lib/zcu_tools/gui/widgets/form/editor.py)解除退休 row 的 parent 後明確隱藏。有焦點時，隱藏仍在原 signal blocker 內，這沿用 [Form 草稿契約](../../lib/zcu_tools/gui/widgets/form/README.md)中 `InputSuggestions` 段所述「退休後不再提交文字」的語意，不讓退休文字因失焦送出。

## 為什麼在現場取樣

正式批次發生 segfault 後，最小同序案例發現 load dialog fixture 只呼叫 `deleteLater()`，沒關閉仍可見且持有焦點的 dialog。`d9595779b` 改成在 load dialog fixture 裡先 `close()`（`basis` commit 當時位於 `tests/gui/app/fluxdep/ui/test_load_dialog.py`，該檔已刪除）。正式批沒有 worker 執行順序，不能由此認定不同位置的崩潰同因。AST 掃描在當時 integration 找到 115 個 teardown 用 `deleteLater()` 的 fixture，其中 63 個未先 close，31 個在 fixture 內顯示視窗。清單是審查線索，不是 63 筆已證實的洩漏。

使用者選擇審查這 63 個：該關的先關，不需要的逐項說明，再補修 guard 找到的清單外案例。只處理顯示視窗的 31 個與 `preview_dialog` 而不加 guard，或只登待辦、繼續正式批次，均未採用。關 guard、改 marker 或 skip／deselect 也不修生命週期，且不保留原驗收。

Guard 也在 focused-branch 測試抓到退休 row 變成可見的獨立視窗。2026-11-17 的 offscreen probe 以當時 main `fa0980cd3` 執行，相關產品程式與 guard 草稿相同：

- 可見 `QDialog` 只排程刪除時，交付 `DeferredDelete` 前仍可見，交付後消失。先交付再取樣，會把原本要抓的只刪不關當成通過。
- `setParent(None)` 當下會隱藏 widget。但若同一輪事件先加入 layout 再解除 parent，layout 排定的延後 show 仍會在 `processEvents()` 時把 `form.row.branch.one` 顯示成 top-level。一般無 parent 的 `QWidget` 也帶 `Qt.Window`，所以只檢查 `QDialog`、`QMainWindow` 或靠 Window flag 分辨都會漏報。
- 在同一 signal blocker 內先解除 parent 再 `hide()`，當時 form owner 的 234 個測試都通過，teardown 沒有可見 top-level。在 blocker 外、解除 parent 前先 hide，則會因 focus-out 提交退休文字，讓原斷言失敗。

## 為什麼不能由 fixture 代關

落地審查發現 `main_window_control_factory` 用新增的 top-level 減去 baseline 推定擁有權。它會在 guard 看到問題前關掉其他 owner 的視窗。`4aa292012` 改成明確登記自有 roots，只退休登記的 trees。[回歸](../../tests/test_gui_window_guard.py)留下未登記的 dialog 和 row；舊 fixture 代關兩者，內層沒報 teardown error，外層預期兩筆而失敗。新寫法讓原 guard 回報類別與 nodeid，再由回歸清理自己留下的視窗。

當時沒有假定另一個 MainWindow 殘留與 form row 同因。後續確認是測試 fixture 的清理責任，`9a6976862` 改為 controller 關閉後對自有視窗呼叫公開 `dispose()`，只改測試，如 [Workflow 視窗 fixture](../../tests/gui/app/measure/_workflow_window.py)。本次未再提出產品留下可見視窗的設計題；若 guard 再抓到產品殘留，由該 owner 判斷與修正，不能讓無關 fixture 代關。

原始 probe 腳本與輸出未入庫。調查基準與交付 tree 見 frontmatter。
