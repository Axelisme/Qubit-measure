---
date: 2026-12-03
status: active
superseded_by: null
related:
  - ../../tests/gui-lifecycle.md#pytest-中的-matplotlib-callback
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

2026-12-03，使用者選擇只在 pytest 改 Matplotlib 的 callback 預設處理器。新建的 registry 若沒明填處理器，就用 `None` 重拋原例外並保留 traceback。明填的處理器不動，產品與 pytest-qt 的例外捕獲也不改。現行安裝與還原時機見 [pytest 中的 Matplotlib callback](../../tests/gui-lifecycle.md#pytest-中的-matplotlib-callback)。

## 為什麼改預設處理器

用 main `791ff8f18` 與 Matplotlib 3.11.0 在 pytest 對照：讓 Agg canvas 的 `draw_event` callback 拋出 `ValueError`。沒有 `QApplication` 時案例失敗；進程先取得 `qapp` 後，Matplotlib 只把 traceback 印到 stderr，案例卻通過。同一個錯誤會不會被測到，取決於前面跑過哪些測試。

選定的補丁委派公開的 `CallbackRegistry` 建構入口，讓 canvas、Axes 等新建 registry 都有一致的預設行為，不巡覽舊 registry，也不讀 Matplotlib 私有狀態。外層 pytest 在載入 conftest 前安裝，巢狀 pytest 結束不還原，直到外層結束才還原。[Qt 進程守衛的裁定](2026-11-27-qt-app-owner.md#結論)另管 app 所有權與 Qt slot、虛擬方法例外，這次不改。

- 只改單一 canvas 的公開例外處理器，對照證實會漏掉另一個 canvas 和 Axes。
- 掃描 stderr 會把一般診斷和例外混在一起。
- Worker 啟動就建 app，只會讓 Matplotlib 提早進入列印例外的 Qt 分支。

重拋可能揭露原先吞掉的測試錯誤。本次不處理 Qt canvas 已刪除時仍排隊的 idle draw。

## 依據

原始對照和探針未入庫。[Matplotlib 3.11.0 的 CallbackRegistry](https://matplotlib.org/3.11.0/api/cbook_api.html#matplotlib.cbook.CallbackRegistry)說明預設處理器與 `None` 的行為。[回歸測試](../../tests/test_pytest_matplotlib_callbacks.py)從 pytest 結果核對有、無 app 時的原例外、正常 callback 和 stderr、明填處理器與巢狀還原。
