"""Qt-free export of accepted dispersive values (ADR-0072)."""

from datetime import datetime, timezone
from pathlib import Path

from zcu_tools.gui.app.analysis_project.core import ExportTarget
from zcu_tools.resources.analysis_source import AnalysisSource
from zcu_tools.resources.dispersive_file import (
    DispersiveFile,
    DispersiveParams,
    PlotTransitions,
    load_dispersive_file,
    save_dispersive_file,
)
from zcu_tools.resources.entry import snapshot, source_path


def export_dispersive_fit(
    output_path: Path,
    g: float,
    bare_rf: float,
    *,
    target: ExportTarget | None = None,
) -> None:
    """Write accepted coupling g and bare resonator frequency bare_rf in GHz.

    The parent of output_path must exist. Preserve plot_transitions from an
    existing readable dispersive file and replace the rest. An invalid path,
    document, target or global field value fails before either file is written.

    With a target, commit only its declared g and bare_rf fields to global
    first, then atomically replace the output. No ledger is written. If output
    I/O fails after a global update, the OSError identifies the updated
    component and output path; there is no cross-file rollback.
    """
    if not output_path.parent.is_dir():
        raise ValueError(
            f"Output parent directory does not exist: {output_path.parent}"
        )
    if output_path.is_dir():
        raise ValueError(f"Output path is a directory: {output_path}")

    global_view = None if target is None else target.entry.parameters()
    if global_view is not None:
        global_path = source_path(global_view)
        if output_path.resolve() == global_path.resolve() or (
            output_path.exists()
            and global_path.exists()
            and output_path.samefile(global_path)
        ):
            raise ValueError(
                f"Output {output_path} must not be the selected entry's global parameters file."
            )

    try:
        transitions = (
            load_dispersive_file(output_path).params.plot_transitions
            if output_path.exists() or output_path.is_symlink()
            else PlotTransitions()
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read existing output {output_path}: {exc}") from exc

    document = DispersiveFile(
        format="zcu.dispersive",
        version=1,
        params=DispersiveParams(g=g, bare_rf=bare_rf, plot_transitions=transitions),
        source=AnalysisSource(
            run_id=None, created_at=datetime.now(timezone.utc).isoformat()
        ),
    )
    updated = []
    if target is not None and global_view is not None:
        with global_view.edit() as draft:
            model = target.require_current(snapshot(draft))
            for field, value in (("g", g), ("bare_rf", bare_rf)):
                if field in type(model).model_fields:
                    draft.set(f"{target.component}.{field}", value)
                    updated.append(field)
    try:
        save_dispersive_file(output_path, document)
    except OSError as exc:
        if target is None or not updated:
            raise
        raise OSError(
            f"Component {target.component!r} global parameters were updated "
            f"({', '.join(updated)}), but output {output_path} was not written: "
            f"{exc}. Fix the error and Export again."
        ) from exc
