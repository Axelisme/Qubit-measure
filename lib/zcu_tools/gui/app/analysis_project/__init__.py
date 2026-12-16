"""Project and source presentation shared by fluxdep and dispersive."""


def spectrum_display_name(name: str) -> str:
    """Shorten a source path to parent/file without changing a bare source name."""
    return "/".join(name.replace("\\", "/").split("/")[-2:])
