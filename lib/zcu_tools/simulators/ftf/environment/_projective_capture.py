"""Attach FTF projection identity to Engine capture records."""

from collections.abc import Generator
from contextlib import contextmanager

from zcu_tools.simulate.evolution import CaptureBuffer, read_capture_metadata


class ProjectiveCapture:
    """FTF-owned provenance alongside a single acquire's Engine recordings."""

    def __init__(self, buffer: CaptureBuffer) -> None:
        self._buffer = buffer
        self.spans: dict[str, object] = {}

    @contextmanager
    def recording(
        self,
        round_index: int,
        point: int,
        span: tuple[float, float],
        provenance: dict[str, object],
    ) -> Generator[None]:
        """Associate one routing.evolve's recording with its FTF origin.

        round_index is the zero-based software round. point is the original
        flattened C-order acquisition index. span gives the absolute start and
        end in ns.

        provenance uses decimal-string Engine row IDs. The history route maps
        them to tuples of DC state indices under histories. The chain route
        supplies a zero-based event_index and maps them to DC state indices
        under nodes. Before the first projection, the event and node state
        are both None.

        On exit, including failure, use the capture ID from the first row
        appended in this scope. With no new row, write nothing. The explicit
        round_index, point and span_ns take precedence over provenance keys.
        """
        before = len(self._buffer.records)
        try:
            yield
        finally:
            records = self._buffer.records
            if len(records) > before:
                capture_id = read_capture_metadata(records[before])["capture_id"]
                self.spans[capture_id] = {
                    **provenance,
                    "round_index": round_index,
                    "point": point,
                    "span_ns": span,
                }
