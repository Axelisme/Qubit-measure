"""Output destinations for one run; serialization belongs to the chosen writers."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ._path_segments import validate_path_segment


def _aware_time(value: datetime, *, field: str) -> None:
    """Reject datetime values that cannot identify an instant."""
    if value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")


def _checked_path(root: Path, destination: Path) -> Path:
    """Resolve relative/absolute destination against root, rejecting symlink escapes."""
    path = root / destination
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"{path}: output escapes its root")
    return path


@dataclass(frozen=True)
class WorkflowRoots:
    """Exact absolute workflow directories returned by workflow_roots.

    result stores small workflow metadata, such as manifest and journal.
    database stores heavy acquisition data. Neither directory need exist;
    this value does not create them or reserve a workflow run identity.
    """

    result: Path
    database: Path


def workflow_roots(
    *, result_path: Path, database_path: Path, workflow: str, run_id: str
) -> WorkflowRoots:
    """Calculate two exact workflow directories without publishing anything.

    result_path and database_path are exact entry directories, not parent roots;
    relative paths become absolute and directories need not exist. workflow is
    the selected workflow name; slash becomes underscore. That normalized name
    and opaque run_id must be nonempty POSIX/Windows-safe single segments, using
    the same rules as SaveLayout. Return each entry's
    workflows/<workflow>_<run_id> directory, keeping the complete run_id.
    Invalid names or a destination resolving outside its entry root raise ValueError.
    Filesystem resolution errors propagate; do not create directories or files,
    reserve names, or require point identity or a save timestamp.
    """
    workflow = workflow.replace("/", "_")
    validate_path_segment(workflow, field="workflow")
    validate_path_segment(run_id, field="run_id")
    result_root = result_path.resolve()
    database_root = database_path.resolve()
    destination = Path("workflows") / f"{workflow}_{run_id}"
    return WorkflowRoots(
        result=_checked_path(result_root, destination),
        database=_checked_path(database_root, destination),
    )


@dataclass(frozen=True)
class SaveLayout:
    """Where one Run's files go, fixed from what the Run captured or its opened file.

    run_path holds data.h5, figures/ and analysis/. labber is the exported copy, or
    None for an opened file, whose data is never rewritten. Both are absolute.
    Asking for a path creates nothing; a symlink inside the entry fails at Save.
    """

    run_path: Path
    labber: Path | None

    @classmethod
    def for_run(
        cls, database_path: Path, *, stem: str, run_id: str, measured_at: datetime
    ) -> "SaveLayout":
        """Place a Run at <stem>_<run_id> under an entry's Database directory.

        stem and run_id must each be one nonempty path component. measured_at must be
        aware; its local date selects the Labber folder. Invalid input raises
        ValueError. Relative database_path resolves now; nothing is created.
        """
        validate_path_segment(stem, field="stem")
        validate_path_segment(run_id, field="run_id")
        _aware_time(measured_at, field="measured_at")
        name = f"{stem}_{run_id}"
        day = measured_at.astimezone()
        folder = Path(f"Labber/{day:%Y}/{day:%m}/Data_{day:%m%d}")
        root = database_path.resolve()
        return cls(root / "runs" / name, root / folder / f"{name}.hdf5")

    @property
    def data(self) -> Path:
        """Return where data.h5 goes."""
        return self.run_path / "data.h5"

    def figure(self, artifact: str, name: str) -> Path:
        """Return where a named figure of artifact goes. Unsafe names raise ValueError."""
        validate_path_segment(artifact, field="artifact")
        validate_path_segment(name, field="figure name")
        return self.run_path / "figures" / f"{artifact}_results_{name}.png"

    def analysis(self, name: str) -> Path:
        """Return where a named analysis JSON goes. Unsafe names raise ValueError."""
        validate_path_segment(name, field="analysis name")
        return self.run_path / "analysis" / f"{name}.json"


def new_run_id(*, at: datetime | None = None) -> str:
    """Return `%Y%m%dT%H%M%SZ-<six lowercase UUID4 hex characters>`.

    at defaults to the current UTC instant. A supplied aware datetime converts
    to UTC; naive input raises ValueError. The suffix is not a cross-process
    reservation or a guarantee against collisions.
    """
    instant = datetime.now(timezone.utc) if at is None else at
    _aware_time(instant, field="at")
    utc = instant.astimezone(timezone.utc)
    # strftime %Y does not pad years below 1000 on every platform.
    return f"{utc.year:04d}{utc:%m%dT%H%M%SZ}-{uuid4().hex[:6]}"
