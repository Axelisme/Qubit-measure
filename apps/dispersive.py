"""Launcher for the dispersive-shift analysis GUI.

Examples:
    uv run python -m apps.dispersive
    uv run python -m apps.dispersive --project-root .. --entry demo --component Q1
"""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

from zcu_tools.gui.app.analysis_project.launcher import (
    add_analysis_entry_cli_options,
    analysis_selection_from_args,
)
from zcu_tools.gui.launcher import (
    add_runtime_cli_options,
    runtime_options_from_args,
)

# Repo root: the apps package lives directly below it.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_dispersive_gui",
        description="Launch the fluxonium dispersive-shift fitting GUI",
    )
    add_runtime_cli_options(parser)
    add_analysis_entry_cli_options(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Launch the analysis GUI with CLI arguments; --help exits before assembly."""
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    # Anchor default result/database paths at the repo root, not cwd.
    project_root = str(Path(args.project_root or PROJECT_ROOT).resolve())

    from zcu_tools.gui.app.dispersive.app import DispersiveGuiBehavior
    from zcu_tools.gui.runtime import launch_gui_runtime

    from zcu_lab.assembly import lab_definitions

    lab = lab_definitions()

    return launch_gui_runtime(
        DispersiveGuiBehavior.spec,
        runtime_options_from_args(args, log_root=PROJECT_ROOT),
        logging_namespaces=lab.logging_namespaces,
        behavior_factory=partial(
            DispersiveGuiBehavior,
            lab,
            selection=analysis_selection_from_args(args, project_root=project_root),
        ),
    )


if __name__ == "__main__":
    sys.exit(main())
