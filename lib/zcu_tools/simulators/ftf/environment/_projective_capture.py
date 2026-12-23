"""Attach FTF projection identity to Engine capture records."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import TypedDict

from zcu_tools.simulate.evolution import (
    CaptureBuffer,
    PathDiagnostics,
    read_capture_metadata,
)


class ProjectiveOrigin(TypedDict):
    """One row's acquisition point, absolute span and source event.

    state is the retained DC level and weight its marginal at handoff.
    Prefix rows have no event or state and carry unit weight.
    """

    point: int
    span_ns: tuple[float, float]
    event_index: int | None
    state: int | None
    weight: float


class ProjectiveCapture:
    """FTF-owned provenance alongside a single acquire's Engine recordings."""

    def __init__(self, buffer: CaptureBuffer) -> None:
        self._buffer = buffer
        self.spans: dict[str, object] = {}

    @contextmanager
    def recording(
        self, round_index: int, floor: float, nodes: dict[str, ProjectiveOrigin]
    ) -> Generator[Callable[[PathDiagnostics], None]]:
        """Join one evolve to its zero-based round, configured floor and row origins.

        Keys are decimal Engine row IDs. Record even failed solves when at
        least one input was frozen. Pass the completed paths to the yielded
        callback for planning and family CPU times. Errors propagate.
        """
        costs: dict[str, object] = {}

        def record_cost(paths: PathDiagnostics) -> None:
            costs["planning_cpu_s"] = paths.frontend_cpu_s
            costs["families"] = {
                name: {
                    "prepare_cpu_s": family.prepare_cpu_s,
                    "apply_cpu_s": family.apply_cpu_s,
                }
                for name, family in paths.routing.items()
            }

        before = len(self._buffer.records)
        try:
            yield record_cost
        finally:
            records = self._buffer.records
            if len(records) > before:
                capture_id = read_capture_metadata(records[before])["capture_id"]
                self.spans[capture_id] = {
                    "round_index": round_index,
                    "floor": floor,
                    "size": len(nodes),
                    "nodes": nodes,
                    **costs,
                }
