"""Session readiness and SoC remote handlers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter


class SessionReadiness(TypedDict):
    """Which Run prerequisites the session has, read in one owner turn.

    entry is an opened entry, active_context its file-backed parameters and soc
    an installed board. point is the selected point's label, None for Global or
    without an entry.
    """

    entry: bool
    active_context: bool
    soc: bool
    point: str | None


def h_state_readiness(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> SessionReadiness:
    del params
    return {
        "entry": adapter.ctrl.has_project(),
        "active_context": adapter.ctrl.has_active_context(),
        "soc": adapter.ctrl.has_soc(),
        "point": adapter.context_control.current_point_label(),
    }


def h_soc_info(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    include_cfg = bool(params["include_cfg"])  # ParamSpec(_bool_default)-validated
    return adapter.ctrl.get_soc_info(include_cfg=include_cfg)
