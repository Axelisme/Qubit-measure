"""Simulation startup source logging at the host installation seam."""

import logging
from pathlib import Path

import pytest
from zcu_tools.simulators.startup import install_simulation_soc


def test_simulation_startup_does_not_log_source_for_failed_install(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def install() -> None:
        raise RuntimeError("install rejected")

    with (
        caplog.at_level(logging.INFO),
        pytest.raises(RuntimeError, match="install rejected"),
    ):
        install_simulation_soc(
            lambda command: command(),
            install,
            logger=logging.getLogger("simulation_startup"),
            source="synthetic",
            model_yaml=tmp_path / "model.yaml",
            profile_yaml=tmp_path / "profile.yaml",
        )

    assert not any(
        message.startswith("Simulation SoC source: ") for message in caplog.messages
    )
