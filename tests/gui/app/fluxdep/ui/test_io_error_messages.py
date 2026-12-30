from pathlib import Path

import pytest
from zcu_tools.gui.app.fluxdep.ui.error_messages import (
    friendly_fit_message,
    friendly_io_message,
)


@pytest.mark.parametrize(
    ("action", "exc", "head", "advice"),
    [
        pytest.param(
            "Load",
            FileNotFoundError("missing pathname"),
            "File not found: 'scan.h5'",
            "Check the path",
            id="missing",
        ),
        pytest.param(
            "Load",
            OSError("file signature not found"),
            "'scan.h5' is not a valid HDF5 file",
            "",
            id="bad-hdf5",
        ),
        pytest.param(
            "Open",
            ValueError("expected v3"),
            "'scan.h5' is not a valid Fluxdep v3 session",
            "Add spectrum…",
            id="raw-instead-of-work-file",
        ),
        pytest.param(
            "Export",
            FileNotFoundError("unable to open file"),
            "Could not write 'scan.h5'",
            "pick a different location",
            id="unwritable",
        ),
        pytest.param(
            "Load",
            ValueError("no frequency axis"),
            "'scan.h5' is not a 2D spectrum",
            "device-value × frequency",
            id="no-frequency-axis",
        ),
        pytest.param(
            "Save",
            RuntimeError("disk failed"),
            "Save of 'scan.h5' failed",
            "",
            id="unknown",
        ),
    ],
)
def test_file_error_keeps_reason_and_identifies_next_step(
    tmp_path: Path,
    action: str,
    exc: Exception,
    head: str,
    advice: str,
) -> None:
    msg = friendly_io_message(action, str(tmp_path / "scan.h5"), exc)
    diagnosis, details = msg.split("\n", maxsplit=1)
    assert diagnosis.startswith(head)
    if advice:
        assert advice in diagnosis
    assert details.strip() == f"Details: {exc}"


@pytest.mark.parametrize(
    ("reason", "advice"),
    [
        ("no database path", "Select a search DB before searching."),
        (
            "sample_f is required for mirror",
            "Set sample_f, or remove the mirror transitions.",
        ),
        ("no valid candidate found in database", "Widen the EJ / EC / EL bounds"),
        (
            "no parameters within the bounds explain",
            "Check the points and transitions, or widen the bounds.",
        ),
        ("no selected points to fit", "select points on a spectrum first."),
    ],
)
def test_search_error_keeps_reason_and_suggests_recovery(
    reason: str, advice: str
) -> None:
    for source in (reason, ValueError(reason)):
        message = friendly_fit_message("Search", source)
        diagnosis, details = message.split("\n", maxsplit=1)
        assert advice in diagnosis
        assert details.strip() == f"Details: {reason}"
