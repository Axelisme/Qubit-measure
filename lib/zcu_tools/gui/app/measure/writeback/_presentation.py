"""Display conventions shared by the writeback ledger and scalar editor."""


def display_unit(unit: str | None) -> str | None:
    """Spell the schema unit for display without changing working values."""
    return "µs" if unit == "us" else unit
