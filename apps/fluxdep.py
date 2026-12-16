"""Launcher for the fluxdep analysis GUI.

Examples:
    uv run python -m apps.fluxdep
"""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

from zcu_tools.gui.launcher import (
    add_runtime_cli_options,
    runtime_options_from_args,
)

# Repo root: the apps package lives directly below it.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_fluxdep_gui",
        description="Launch the fluxonium flux-dependence fitting GUI",
    )
    add_runtime_cli_options(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Launch the analysis GUI with CLI arguments; --help exits before assembly."""
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    from zcu_tools.gui.app.fluxdep.app import FluxDepGuiBehavior
    from zcu_tools.gui.runtime import launch_gui_runtime

    from zcu_lab.assembly import lab_definitions

    lab = lab_definitions()

    return launch_gui_runtime(
        FluxDepGuiBehavior.spec,
        runtime_options_from_args(args, log_root=PROJECT_ROOT),
        logging_namespaces=lab.logging_namespaces,
        behavior_factory=partial(
            FluxDepGuiBehavior,
            lab,
            simulation_root=PROJECT_ROOT / "Database" / "simulation",
        ),
    )


if __name__ == "__main__":
    sys.exit(main())
