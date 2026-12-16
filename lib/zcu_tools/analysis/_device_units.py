"""Shared classification of unit labels for compatibility and frame output."""


def recorded_device_unit(unit: object) -> str | None:
    """Return the original recorded label, or None for an unspecified unit."""
    if unit is None:
        return None
    if not isinstance(unit, str):
        raise ValueError("unit must be a string or None")
    if not unit.strip() or unit in ("native", "a.u."):
        return None
    return unit
