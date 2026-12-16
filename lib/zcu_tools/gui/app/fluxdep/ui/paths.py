"""Default database selection for the Fluxdep Search form."""

from pathlib import Path


def default_database_file(simulation_root: Path) -> str:
    """Return the first bundled fluxonium HDF5 database, or empty when none exists."""
    if not simulation_root.is_dir():
        return ""
    candidates = sorted(
        path
        for path in simulation_root.iterdir()
        if path.name.startswith("fluxonium") and path.suffix in (".h5", ".hdf5")
    )
    return str(candidates[0]) if candidates else ""
