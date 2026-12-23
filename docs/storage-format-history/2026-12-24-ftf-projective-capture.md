# FTF 投影合批的除錯檔

**讀者：** framework-dev、agent。判別合批前後的投影來源與 gate 診斷欄位。

同一個 `capture_id` 可以對應多個掃描點。原本 `metadata.ftf.projective_spans[capture_id]` 的 `point`、`event_index` 和 `span_ns` 改由 `nodes` 下的 Engine 列 ID 查詢。原來的值是能態索引或 `null`，新值是含 `state` 的物件。權重、批次大小與計時見 [FTF debug capture](../../lib/zcu_tools/simulators/ftf/environment/README.md#debug-capture)。

[Engine capture](../../lib/zcu_tools/simulate/evolution/README.md#engine-capture) 的 `routing-guards-v1` metadata 增加選填的 `gate_plays` 與 `gate_build_cpu_s`。舊檔沒有這兩欄，不能據此判定沒有建置或播放。physical v4 不變。

新版可讀舊 Engine record，舊 reader 會拒絕含新欄位的 record。處理舊版 FTF 點級 metadata 時使用 `02a936a41` 的布局。原檔不改，不遷移。
