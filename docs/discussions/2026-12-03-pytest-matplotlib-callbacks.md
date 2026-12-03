---
date: 2026-12-03
status: active
superseded_by: null
related:
  - ../../tests/README.md#pytest-中的-matplotlib-callback
  - ../../tests/_matplotlib_callbacks.py
  - ../../tests/test_pytest_matplotlib_callbacks.py
  - 2026-11-27-qt-app-owner.md
basis:
  repo_commit: 791ff8f18b76b2f81f8a49d33c674147e365b43e
  external_sources:
    - Matplotlib 3.11.0
---

# pytest 中的 Matplotlib callback 例外

## 結論

2026-12-03，使用者對 pytest 專用的 callback 預設處理器回覆「好，採用」。外層 pytest 在載入 conftest 前安裝補丁，新 registry 省略例外處理器時使用 Matplotlib 的 `None`，重拋原例外並保留 traceback。明定的處理器原樣保留。巢狀 pytest 結束不還原外層設定，只有外層結束才還原。做法與邊界記在 [tests README](../../tests/README.md#pytest-中的-matplotlib-callback)。

## 問題

在 main `791ff8f18` 與 Matplotlib 3.11.0 的 pytest 對照中，讓 Agg canvas 的 `draw_event` callback 故意拋出 `ValueError`。進程沒有 `QApplication` 時，pytest 判定案例失敗。同一進程先取得 `qapp` 後，Matplotlib 把 callback traceback 印到 stderr，pytest 卻判定案例通過。先跑過哪些測試，因而改變了同一個 callback 錯誤的結果。

## 考慮過的選項與比較

- 在 pytest 期間委派公開的 `CallbackRegistry` 建構入口，只改省略處理器的預設值。這個做法涵蓋 canvas、Axes 和其他新建 registry，不巡覽已建立的 registry，也不依賴 Matplotlib 私有狀態。採用。
- 沿用 [2026-11-27 的 Qt 所有權與捕獲決策](2026-11-27-qt-app-owner.md)。仍由 `qapp` 按需提供一個進程共用的 app。Qt slot 和虛擬方法的例外仍由 pytest-qt 捕獲；本次處理的是 Matplotlib registry 內原本可能只列印的例外。

## 被否決的選項與理由

- 只設定單一 canvas 的公開例外處理器。對照證實另一個 canvas 和 Axes 的 registry 仍用各自的預設處理器。
- 掃描 stderr 判定測試失敗。一般診斷也會寫 stderr，不能用輸出位置區分例外和正常訊息。
- 在 worker 啟動時先建 `QApplication`。這會讓 Matplotlib 更早進入只列印 callback 例外的 Qt 分支，不能讓原本被吞掉的例外造成測試失敗。

## 留下的問題

選用重拋預設可能揭露原本被吞掉的測試錯誤。這次沒有改產品例外政策，也沒有處理已刪除 Qt canvas 的 pending idle draw。

## 依據

原始對照與單一 canvas 探針的工作檔未入庫。上文記下了足以區分選項的結果。Matplotlib 3.11.0 的 [`CallbackRegistry` 文件](https://matplotlib.org/3.11.0/api/cbook_api.html#matplotlib.cbook.CallbackRegistry)說明預設處理器與 `None` 的行為。[pytest 回歸測試](../../tests/test_pytest_matplotlib_callbacks.py)用真實 pytest 核對有、無 app 的失敗結果及原 traceback，也檢查正常 callback、一般 stderr、明定處理器與巢狀還原。
