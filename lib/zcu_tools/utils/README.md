# zcu_tools.utils

**讀者：** framework-dev。共用 helper、cache 與原子檔案替換機制。

`utils` 放可被 experiment / GUI 共用、且不反向依賴上層 domain 的 helper。
資料檔格式、讀寫與 streaming 見 `zcu_tools.datafile`。

[`utils.data_sync`](data_sync/README.md) 管理固定版 rclone、傳輸根設定與 checkout 資料連結。單向傳輸執行 rclone `copy` 或 `sync`。雙向同步由套件比對本機與 Google Drive，rclone 只傳檔案內容。
`scripts/sync_data.py` 注入 checkout；套件不從安裝位置推導資料根，也不匯入 scripts。

Package 初始化不載入 QICK。`format_obj` 在 caller 呼叫時才載入 QickParam，保留其
既有字串轉換；通用數值 helper 與 `deepupdate` 不要求 QICK。

套件定位見 [ADR-0072〈模組定位〉](../../../docs/adr/0072-module-boundaries.md#模組定位)。

## Session logging

`utils.logging_setup.setup_session_logging` 設定程序的 stderr 與 session log。
檔案只用一個 root handler。`debug_namespaces` 列出的 logger 及其子 logger 寫 DEBUG
以上，其餘傳到 root 的 logger 只寫 WARNING 以上。命名空間重疊不會寫出重複紀錄。
傳空 tuple 時，檔案只收 WARNING 以上。Python warnings 經 `py.warnings` 進入 logging。
stderr 一律寫 WARNING 以上，即使不產生檔案。此 helper 不寫 stdout。

`session_log_path` 依呼叫端指定的 `group` 與 `app_name` 在
`<log_root>/logs/<group>/<app_name>/` 產生帶時間戳的路徑。
開啟預設檔案前，`purge_old_logs` 嘗試刪除最新 `retain` 份以外的既有 log，預設保留 10 份。
刪除時遇到 `OSError` 就略過該檔，因此舊檔可能超過此數量。
若指定 `log_file`，helper 直接使用該路徑並跳過舊檔清理。兩種路徑都以 `w` 模式開啟，清空既有內容。
同一程序再次設定 logging 時，只替換 helper 自己安裝的 handlers。

## User cache root

`cache.user_cache_root()` 提供 GUI persistence 與 session discovery 共用的根目錄。
`ZCU_TOOLS_CACHE_DIR` 可指定非空的絕對路徑，空字串或相對路徑會 raise ValueError。
未設定時使用 `platformdirs.user_cache_dir("zcu_tools", "zcu_tools")`。
平台查詢失敗時改用 `<tempdir>/.zcu_tools`。函式不建立目錄，也不快取環境變數。

## Atomic replacement

`atomic_replace(source, destination)` 只重試 Windows sharing／lock violation，
以 monotonic clock 限制重試約 0.5 秒。其他錯誤與持續鎖定的最後例外原樣傳播。
各保存 owner 負責關檔、清理暫存檔、提交與錯誤轉譯。此 helper 的保證限於單次原子替換，跨檔一致性與掉電恢復由上層處理。

## fitting helpers

Fitting 契約見 `zcu_tools.analysis.fitting` 的 [README](../analysis/fitting/README.md)。

## throttle / interpolation helpers

`utils.func_tools.min_interval` 的參數是 duty-cycle ratio，不是秒數間隔；callback
是否執行取決於上一輪執行耗時與兩次呼叫間隔的比例。`utils.math.IDWInterpolation`
是 autofluxdep predictor residual correction 的純 Python helper，空資料回傳 0，
一點資料回傳常數，兩點資料線性內插/外插，多點資料使用 nearest-k weighted
linear regression。

## debug helpers

`utils.debug.enable_debug`、`disable_debug` 與 `debug_scope` 設定、清除或暫時啟用指定 module namespace 的 debug logging。
`utils.debug.log_current_exception` 透過 caller-owned logger 記錄目前 active
exception；若 exception 來自 Pyro 且包含 `_pyroTraceback`，會把 remote traceback
文字併入同一筆 log record，由 logging handler 決定輸出位置。

## process helpers

`smooth_signal1d` 與 `smooth_signal_nd` 共用 `SmoothingOptions`，集中 method、sigma 與
wavelet threshold 設定。作用的 axis／axes 由各 caller 獨立指定，省略 options 使用原預設。

`utils.process` 保留 ndarray dtype 形狀的 helper 會優先使用 numpy ufunc
（例如 `np.subtract`）來表達泛型 array 運算。這比在 `NDArray[T]` 上直接使用
Python 運算子更容易讓 numpy stub 維持 dtype 關係，也避免用 `cast()` 補洞。

Program 與離線分析共用 `shot_classification`。Circle 的等距與 radius 邊界不納入 g/e，第三類是 other。Gaussian region 積分使用相同的圓與半平面交集。
`nearest_centroid3(signals, g_center, e_center, f_center)` 保留 IQ array 形狀，回傳 int64 的 0/1/2 labels。Euclidean 距離等距時依 g/e/f 取第一個，沒有拒判區。它拒絕非有限 IQ／中心與重複中心，不做 normalization 或 offset subtraction。Reference 分析與 acquire 共用此規則。
