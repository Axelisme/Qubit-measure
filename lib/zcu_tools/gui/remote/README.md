**讀者：** framework-dev。組裝 NDJSON RPC adapter，查參數驗證、回覆送出及本機 discovery。

# `zcu_tools.gui.remote`

## 組裝與放行

將 app 的握手資料、method registry 和回覆後動作裝入 [`RemoteAppSpec`](control_service.py)。建立 `RemoteControlServiceBase` 時另傳 socket options、owner scheduler 和 app 已持有的 `ControlIdentity`；呼叫 `start()` 才開 socket。

[ADR-0068〈分層與連線〉](../../../../docs/adr/0068-remote-transport.md#分層與連線)定義認證與 RPC／MCP 分工；[〈Method 與一致性〉](../../../../docs/adr/0068-remote-transport.md#method-與一致性)說明 owner dispatch、唯讀等待的例外及未確認的 mutation 為何不可盲目重送。[ADR-0070〈RPC 與 GUI 寫入〉](../../../../docs/adr/0070-control-identity.md#rpc-與-gui-寫入)定義 holder、observer 和本機唯讀的門檻。Measure 專屬方法、回覆和診斷見 [Measure RPC 契約](../app/measure/remote/README.md)。

## 參數驗證

[`ParamSpec`](param_spec.py) 的 docstring 區分 schema 和驗值。普通 `ARRAY` 只驗外層 list，不驗宣告的 item schema；`NUMBER_PAIRS` 則驗每組的形狀與有限數值。選項值由方法的領域契約提供；例如 [Measure 的具名視窗](../app/measure/remote/README.md#named-dialogs) 從 `DialogName` 產生 enum，transport 不另存一份。領域 owner 用同一常數宣告範圍並驗值，有相依限制則寫入 `description`。`omit_when_missing` 不等於 `nullable`。

[`validate_params`](param_spec.py) 成功時忽略未宣告的參數。宣告欄位有錯時，只將第一個錯誤放入單行 `invalid_params` 訊息。診斷的 `error.data.params` 按宣告順序列 `{name, type, required}`，`type` 用 JSON Schema 表示，任意 JSON 為 `"json"`。`error.data.unknown` 按請求順序列未宣告的 `{name}`，有相近的宣告名才附 `suggestion`，沒有未知參數則回空 list。預期錯誤的共用分類見 [GUI 的 Expected Errors](../README.md#expected-errors-expected_errorpy)。

## 回覆與連線

每則 NDJSON request 或 response 最多 8 MiB UTF-8 bytes，不含換行。不分批；[Measure〈Context snapshot〉](../app/measure/remote/README.md#context-snapshot)列完整 context 失敗後可改用的查詢。每條連線有 16 MiB 待送預算，包含 queue 和 writer 正在送的完整 encoded frame，送完才釋放。Socket 暫不可寫時 writer 保存 byte cursor，接續傳送，不重送整個 frame。掉線（含超預算）由 I/O thread 叫 router 清理；主動 `stop()` 則由 State owner 同步叫 router，再退役各連線的 queue。

若 RPC 回覆無法編碼，endpoint 嘗試送有界的 `internal` 錯誤，reason 為 `response_encoding_failed`。若 fallback 仍不能編碼或 reply queue 拒收，終止該連線。Push 有獨立的 drop policy，見 [`NdjsonRpcEndpoint`](rpc_endpoint.py)；這些規則不解讀 method、guard 或 operation。

[`NdjsonRpcEndpoint.reply_ok`](rpc_endpoint.py) 的 `on_complete` 綁定這一則回覆，完成的 thread 在 transport lock 外呼叫一次。Callback 不可阻塞。`ReplyDelivery` 的成功及失敗條件見同一 docstring，不能從成功推論 peer 已讀。要將後續動作交 owner thread，用 [`RemoteAppSpec.reply_continuations`](control_service.py)；這不是 transport 重試或回滾。實例見 [Measure〈Shutdown receipt〉](../app/measure/remote/README.md#shutdown-receipt)。Controller 診斷走獨立投遞，見 [ADR-0068〈事件與錯誤〉](../../../../docs/adr/0068-remote-transport.md#事件與錯誤)。

## 本機 discovery

[`session_discovery`](session_discovery.py) 在 `user_cache_root()/sessions` 寫入執行中的控制 socket 資料，Measure 檔名是 `measure.json`。GUI 與 MCP 要在同一主機以同一使用者、同一 cache root 取用。同一 cache root 只為每個 app 登記一個 instance；平行執行要隔離 cache root。要隔離工作環境，見 [User cache root](../../utils/README.md#user-cache-root) 的 `ZCU_TOOLS_CACHE_DIR`。
