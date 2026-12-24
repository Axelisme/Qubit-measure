"""Back up one YAML document outside its project, then replace it atomically."""

from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from ruamel.yaml import YAML
from zcu_tools.utils.atomic import atomic_replace


def replace_yaml(
    path: Path,
    original: bytes,
    document: Mapping[str, object],
    *,
    backup: Path,
) -> None:
    """Save original as the new file backup, then write document to path.

    original is the content the caller read under its write lock. Choose backup
    with upgrade_backup_path. The backup is complete before path changes; any
    failure, including an existing backup file, leaves path untouched and raises.
    """
    with TemporaryDirectory(dir=path.parent) as temp:
        candidate = Path(temp) / path.name
        with candidate.open("w", encoding="utf-8") as stream:
            YAML(typ="rt").dump(document, stream)
        candidate.chmod(path.stat().st_mode)
        backup.parent.mkdir(parents=True, exist_ok=True)
        stream = backup.open("xb")
        try:
            with stream:
                stream.write(original)
        except BaseException:
            backup.unlink()
            raise
        atomic_replace(candidate, path)
