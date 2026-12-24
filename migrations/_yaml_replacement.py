"""Back up one YAML document outside its project, then replace it atomically."""

from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from ruamel.yaml import YAML
from zcu_tools.resources.upgrade_backup import upgrade_backup_path
from zcu_tools.utils.atomic import atomic_replace


def replace_yaml(
    path: Path,
    original: bytes,
    document: Mapping[str, object],
    *,
    backup_root: Path | None,
) -> Path:
    """Write document to path and return the new backup file holding original.

    original is the content the caller read under its write lock. The backup
    location follows upgrade_backup_path, which raises ValueError when a
    standalone path has no backup_root. The backup is complete before path
    changes; any failure leaves path untouched and raises.
    """
    backup = upgrade_backup_path(path, backup_root=backup_root)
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
    return backup
