"""Project and source presentation shared by fluxdep and dispersive."""

from pathlib import PurePosixPath


def default_output_name(source: str, suffix: str) -> str:
    """Append an output suffix (including its extension) to a source stem.

    A native data.h5 run uses its parent directory name if present. Both path
    separators are accepted so a reopened project can name outputs on any OS.
    An empty source returns an empty suggestion. No filesystem access occurs.
    """
    path = PurePosixPath(source.replace("\\", "/"))
    stem = (path.parent.name or path.stem) if path.name == "data.h5" else path.stem
    return f"{stem}{suffix}" if stem else ""


def spectrum_display_name(name: str) -> str:
    """Shorten a source path to parent/file without changing a bare source name."""
    return "/".join(name.replace("\\", "/").split("/")[-2:])
