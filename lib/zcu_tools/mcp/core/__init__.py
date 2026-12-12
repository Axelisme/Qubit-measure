"""Transport and tool infrastructure for the Measure MCP server.

``bridge`` owns TCP request/reply routing and the GUI subprocess lifecycle.
``stdio_server`` owns tool generation and the JSON-RPC loop with the MCP host.
Both consume wire primitives from ``zcu_tools.gui.remote``, which also owns the
GUI's RPC endpoint.
"""
