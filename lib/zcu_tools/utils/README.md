**讀者：** framework-dev。查找共用 logging、cache、檔案替換與數值 helper。

# `zcu_tools.utils`

`utils` 放共用 helper，不反向依賴上層領域模組。接縫與放置條件見 [ADR-0072〈能力模組的兩類〉](../../../docs/adr/0072-module-boundaries.md#能力模組的兩類)和[〈模組定位〉](../../../docs/adr/0072-module-boundaries.md#模組定位)。資料檔讀寫用 [datafile](../datafile/README.md)；同步資料目錄與 checkout 連結用 [data_sync](data_sync/README.md)。

## 實驗時鐘

[`ExperimentClock`](clock.py) 在單調時間上加一筆非負餘額。`now()` 讀實驗秒數，`advance(seconds)` 只接受非負有限秒數。`with clock.interval(physical_s) as interval` 成功結束時，餘額變為 `max(0, 原餘額 + (物理秒數 − 實際耗時))`。例如第一段 100 秒只花 1 秒，第二段 10 秒花了 30 秒，餘額先增至 99 秒再降至 79 秒，合計經過 110 秒。

區間內用 `interval.elapsed_s()` 讀基礎耗時。`finish_timing()` 固定計時終點，後續驗證仍可取消。例外離開或呼叫 `cancel()` 都保留原餘額。推進與開區間先驗證秒數，負值或非有限值拋出 `ValueError`。為免結算後時間倒退，區間內讀實驗時間、推進或再開區間都拋出 `RuntimeError`。[模擬取數](../program/v2/simulation/README.md#completed-round-credit)定義哪些工作計入一輪。

## Session logging

[`logging_setup.setup_session_logging`](logging_setup.py) 把 stderr 留給 WARNING 以上；不寫 stdout。Session log 用單一 root file handler：選定的 `debug_namespaces` 及其後代收 DEBUG 以上，其餘到 root 的訊息只收 WARNING 以上。Python warnings 經 `py.warnings` 進入 logging。空的 namespaces 只收 WARNING 以上，重疊 namespaces 不重複寫。

同檔的 `session_log_path` 以 caller 的 group、app name 和時間戳組成 log path，`purge_old_logs` 清理同類的舊檔。[MCP call log](../mcp/core/call_log.py) 也用這兩個函式，以自己的檔名結尾區分，不清 session log。`setup_session_logging` 預設會清理舊 log；顯式給 `log_file` 則跳過清理。開檔會清空同名檔，再次設定只替換此 helper 安裝的 handlers。預設保留份數和刪除失敗的處理見 `setup_session_logging`、`purge_old_logs` 的 docstring。

## User cache root

[`cache.user_cache_root`](cache.py) 定義 GUI persistence／discovery 共用的根目錄。可用非空絕對路徑 `ZCU_TOOLS_CACHE_DIR` 覆寫。不覆寫時查平台目錄；查詢失敗回 `<tempdir>/.zcu_tools`。它不建立目錄，也不快取環境變數。

## Atomic replacement

[`atomic.atomic_replace`](atomic.py) 只重試 Windows 的 sharing／lock violation。重試期限和錯誤傳遞見 docstring。這個 helper 只做單次替換。呼叫端負責關檔、清理暫存、提交、錯誤轉譯及跨檔一致性，不把成功替換當成斷電恢復保證。

## 其他入口

| 需求 | 接縫 |
| --- | --- |
| 限制 callback 佔用時間 | [`func_tools.min_interval`](func_tools.py) 接受 duty-cycle 比例，不是秒數。 |
| 內插或外插殘差 | [`math.IDWInterpolation`](math.py)；資料點數決定常數、線性或鄰點加權回歸。 |
| 平滑訊號 | [`process`](process.py) 的 `smooth_signal1d`、`smooth_signal_nd` 共用 `SmoothingOptions`；axis 或 axes 由 caller 指定。 |
| 調整 debug 範圍或記錄當前例外 | [`debug`](debug.py) 提供 namespace 控制和 `log_current_exception`，後者把可取得的 Pyro remote traceback 併入當筆 log。 |
| 分類 shot | [`shot_classification`](shot_classification.py) 定義 circle 的邊界、linear 嚴格高於門檻才算 e 的規則，以及 `nearest_centroid3` 的輸入、等距規則和 labels；取數和離線參考分析用同一規則。校準資料的形狀見 [cfg_model〈Module 模型〉](../cfg_model/README.md#module-模型)。 |
| 擬合 | 使用 [analysis.fitting](../analysis/fitting/README.md)。 |

在 `utils.process` 中，要保留泛型 array dtype 時，優先用 NumPy ufunc（例如 `np.subtract`），讓型別檢查能保留 dtype 關係。

匯入 utils 不載入 QICK；[`format_obj`](__init__.py) 在呼叫時才載入 `QickParam`。
