"""SGS100A setup limits observed at the VISA session boundary."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from zcu_tools.device.sgs100a import RohdeSchwarzSGS100A, RohdeSchwarzSGS100AInfo


def _make_sgs100a() -> tuple[RohdeSchwarzSGS100A, MagicMock]:
    """Return a driver and its VISA session double, which answers every query with 0."""
    manager = MagicMock()
    session = manager.open_resource.return_value
    session.query.return_value = "0"
    return RohdeSchwarzSGS100A("SGS::INSTR", manager), session


@pytest.mark.parametrize("power", [25.01, -120.01])
def test_setup_rejects_power_outside_limits_before_any_write(power: float) -> None:
    device, session = _make_sgs100a()
    cfg = RohdeSchwarzSGS100AInfo(
        address=device.address, output="on", freq_Hz=5e9, power_dBm=power
    )
    with pytest.raises(ValueError, match="dBm is outside expected range"):
        device.setup(cfg)
    session.write.assert_not_called()


@pytest.mark.parametrize("power", [25.0, -120.0])
def test_setup_writes_every_setting_at_power_limits(power: float) -> None:
    device, session = _make_sgs100a()
    cfg = RohdeSchwarzSGS100AInfo(
        address=device.address, output="on", freq_Hz=5e9, power_dBm=power
    )
    device.setup(cfg)
    assert [call.args[0] for call in session.write.call_args_list] == [
        ":OUTPut 1",
        ":IQ:STAT 0",
        ":SOUR:FREQ 5000000000.00",
        f":SOUR:POW:POW {power:.2f}",
    ]
