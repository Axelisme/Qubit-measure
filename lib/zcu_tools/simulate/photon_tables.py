"""One environment's photon tables, shared by exact model content."""

from collections import OrderedDict

from .numeric_cache import NumericCache
from .photon_transitions import PhotonModel, PhotonTable


class PhotonTableCache:
    """Keep one growing table per photon model, evicting the least recently used.

    A preparation borrows tables with table(), holds them until it ends, then
    calls save() and resize(). Only resize() counts their growth and evicts, so
    one preparation never rebuilds a table, even with a zero limit. A caller may
    go on using an evicted table. Results never depend on the limit. Serialize
    all calls. Invalid limits raise ValueError.
    """

    def __init__(self, *, max_bytes: int) -> None:
        self.resident_bytes = 0
        """Bytes in the retained models and tables at the last resize."""
        self._tables: OrderedDict[bytes, PhotonTable] = OrderedDict()
        self._sizes: dict[bytes, int] = {}
        self._borrowed: set[bytes] = set()
        self.resize(max_bytes)

    def table(
        self, model: PhotonModel, *, disk: NumericCache | None = None
    ) -> PhotonTable:
        """Borrow the table for this exact model without building any rows.

        disk is where this preparation reads and saves rows. None uses no disk,
        even if an earlier preparation gave the same table one.
        """
        key = model.content_key
        table = self._tables.get(key)
        if table is None:
            table = self._tables[key] = PhotonTable(model)
        table.disk = disk
        self._tables.move_to_end(key)
        self._borrowed.add(key)
        return table

    def save(self) -> None:
        """Write each table borrowed since the last resize to its disk if it grew."""
        for key in self._borrowed:
            self._tables[key].save()

    def resize(self, max_bytes: int) -> None:
        """Count the borrowed tables' growth, then evict to this many bytes now.

        max_bytes is a nonnegative integer. Zero keeps no table for later.
        """
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("photon table max_bytes must be a nonnegative integer")
        for key in self._borrowed:
            size = self._tables[key].nbytes
            self.resident_bytes += size - self._sizes.get(key, 0)
            self._sizes[key] = size
        self._borrowed.clear()
        while self.resident_bytes > max_bytes:
            key, _ = self._tables.popitem(last=False)
            self.resident_bytes -= self._sizes.pop(key)
