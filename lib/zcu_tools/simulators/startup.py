"""SoC installation for simulation startup callers, without a GUI dependency."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from logging import Logger
from pathlib import Path


def install_simulation_soc(
    on_owner: Callable[[Callable[[], None]], None],
    install: Callable[[], None],
    *,
    logger: Logger,
    source: str,
    model_yaml: Path | None,
    profile_yaml: Path | None,
) -> None:
    """Install a simulated board and log its source in the same owner command.

    on_owner runs a command synchronously on the session owner. install
    publishes the prepared board and config using that session's normal
    installation path. Its errors propagate without logging a source.
    logger must reach the existing session log at INFO. source names the
    environment. Pass the resolved model and profile paths used to build it,
    or None for each setting that did not come from a YAML file. The record
    contains only these identifiers and the process ID, not file contents.
    """

    def publish() -> None:
        install()
        logger.info(
            "Simulation SoC source: %s",
            json.dumps(
                {
                    "pid": os.getpid(),
                    "source": source,
                    "model_yaml": str(model_yaml) if model_yaml is not None else None,
                    "profile_yaml": str(profile_yaml)
                    if profile_yaml is not None
                    else None,
                }
            ),
        )

    on_owner(publish)
