**讀者：** framework-dev。區分工作站的 SoC proxy、板端服務和 GUI 連線管理。

# `zcu_tools.qick_remote`

工作站使用 [`make_soc_proxy`](pyro.py) 取得 SoC proxy 與 `QickConfig`。不再使用時呼叫同檔的 `release_soc_proxy` 後丟棄 proxy；若繼續呼叫舊 proxy，Pyro 會重連。GUI 何時配對、換板及釋放見 [Session〈SoC 配對與釋放〉](../gui/session/README.md#soc-配對與釋放)。要查連線失敗或釋放 proxy 的 log，見 [GUI 的 SoC 連線服務](../gui/session/services/connection.py)。

板端使用 Python 3.8。從[腳本入口](../../../scripts/README.md#gui-與板端-server)選擇啟動方式；repo root 和 `lib/` 都必須可匯入。[`start_server`](pyro.py) 在板端啟動時才從 [`bitfiles`](../../../bitfiles/README.md) 取所選版本的檔案，工作站匯入 client 不載入板端資產 package。

這裡的 Pyro 連線只連 QICK，不處理 GUI 的 RPC 或 MCP。見 [ADR-0072〈模組定位〉](../../../docs/adr/0072-module-boundaries.md#模組定位)。
