"""Observable failures when binding the Results index Database."""

from pathlib import Path
from stat import S_IMODE

import pytest
from zcu_tools.gui.app.measure.services.results_index import scan_results

from tests.gui.app.measure._directory_link import link_directory


def _deny_directory_listing(root: Path, request: pytest.FixtureRequest) -> str:
    mode = S_IMODE(root.stat().st_mode)
    try:
        root.chmod(0)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"cannot set directory access permissions: {error}")
    request.addfinalizer(lambda: root.chmod(mode))
    try:
        next(root.iterdir(), None)
    except PermissionError as error:
        return error.strerror or str(error)
    pytest.skip("the test process can still list the directory after chmod")


@pytest.mark.parametrize("fault", ["missing", "dangling", "file", "unreadable"])
def test_data_root_faults_are_distinct_from_missing_roots(
    tmp_path: Path, request: pytest.FixtureRequest, fault: str
) -> None:
    denied_reason = ""
    root = tmp_path / "Database"
    if fault == "dangling":
        target = tmp_path / "target"
        target.mkdir()
        link_directory(root, target)
        target.rmdir()
    elif fault == "file":
        root.write_text("not a directory", encoding="utf-8")
    elif fault == "unreadable":
        root.mkdir()
        denied_reason = _deny_directory_listing(root, request)

    # A scoped scan must not turn an inaccessible directory into an empty one.
    index = scan_results(tmp_path, entries=("alpha",))
    assert not index.runs
    reasons = [issue.reason for issue in index.issues]
    assert all(issue.entry is None and issue.path == root for issue in index.issues)
    if fault == "missing":
        assert not reasons
        assert not root.exists()
    else:
        [reason] = reasons
        assert reason
        if fault == "dangling":
            assert "directory target" in reason
        elif fault == "unreadable":
            assert denied_reason in reason
