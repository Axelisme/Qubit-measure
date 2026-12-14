"""Project and source presentation shared by fluxdep and dispersive."""


def spectrum_display_name(name: str) -> str:
    """Shorten a source path to parent/file; return a checkpoint group unchanged."""
    return "/".join(name.split("/")[-2:])
