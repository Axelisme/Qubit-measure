"""App-agnostic transport for GUI remote control and the MCP bridge.

Measure uses this transport. This package does not import app modules or
eagerly load its submodules —
each module is imported on demand, so the import-clean primitives stay free of Qt
even though the transport mechanisms pull it in. Two tiers:

- **Import-clean wire primitives** (no Qt, no matplotlib): ``framing`` (NDJSON),
  ``errors`` (envelopes), ``wire`` (Request/Response + field coercion),
  ``param_spec`` (the ParamSpec schema engine), ``method_spec``
  (MethodSpec/BoundMethod + ``build_method_registry``).
- **Transport mechanism**: ``rpc_endpoint`` — the Qt-free
  ``NdjsonRpcEndpoint`` GUI-side server (socket + framing + handshake + push
  fan-out). ``RemoteControlServiceBase`` receives an injected ``OwnerScheduler``
  for State-owner dispatch. The TCP client ``McpBridge`` lives in
  ``zcu_tools.mcp.core.bridge``. The MCP stdio loop lives separately in
  ``zcu_tools.mcp.core.stdio_server``. Both consume the wire primitives above.

Measure owns its dispatch tables, method specs, router and domain commands.
Shared dispatch checks the application control identity before owner-thread
writes. The measure MCP server lives under ``zcu_tools.mcp.measure``; it does not keep a
second copy of application state.
"""
