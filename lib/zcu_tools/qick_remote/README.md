**讀者：** framework-dev。區分工作站的 SoC proxy、板端服務和 GUI 連線管理。

# `zcu_tools.qick_remote`

工作站使用 [`make_soc_proxy`](pyro.py) 取得控制 SoC 的 proxy 和包裝 `soc.get_cfg()` 回覆的 `QickConfig`。要看板卡通道設定，見 [Program 的 `describe_soc`](../program/soc_summary.py)。不再使用時呼叫同檔的 `release_soc_proxy`，並依其 docstring 丟棄 proxy，避免重新連線。GUI 何時配對、換板及釋放見 [Session〈SoC 配對與釋放〉](../gui/session/README.md#soc-配對與釋放)。要查連線失敗的回報或釋放 proxy 的 log，見 [GUI 的 SoC 連線服務](../gui/session/services/connection.py)。

板端的 Python 版本、匯入路徑與啟動方式由[板端 server 腳本入口](../../../scripts/README.md#gui-與板端-server)說明。[`start_server`](pyro.py) 在板端啟動時才從 [`bitfiles`](../../../bitfiles/README.md) 取所選版本的檔案，工作站匯入 client 不載入板端資產 package。

這裡的 Pyro 連線只連 QICK，不處理 GUI 的 RPC 或 MCP。見 [ADR-0072〈模組定位〉](../../../docs/adr/0072-module-boundaries.md#模組定位)。
