"""Frequency and power limits of the RF sources, in settings and in driver setters."""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError
from zcu_tools.device import mg3692, sgs100a

type RfSource = sgs100a.RohdeSchwarzSGS100A | mg3692.AnritsuMG3692
type RfInfo = sgs100a.RohdeSchwarzSGS100AInfo | mg3692.AnritsuMG3692Info

INFOS: list[RfInfo] = [
    sgs100a.RohdeSchwarzSGS100AInfo(address="RF::INSTR", output="on", freq_Hz=5e9),
    mg3692.AnritsuMG3692Info(address="RF::INSTR", output="on", freq_Hz=5e9),
]
# (settings, field, lowest allowed, highest allowed)
LIMITS = [
    pytest.param(info, field, low, high, id=f"{info.type}-{field}")
    for info, module in zip(INFOS, (sgs100a, mg3692), strict=True)
    for field, low, high in (
        ("freq_Hz", module.MIN_FREQ_HZ, module.MAX_FREQ_HZ),
        ("power_dBm", module.MIN_POWER_DBM, module.MAX_POWER_DBM),
    )
]


def _connect(info: RfInfo) -> tuple[RfSource, MagicMock]:
    """Return the driver for info and its VISA session double; queries answer 0."""
    manager = MagicMock()
    session = manager.open_resource.return_value
    session.query.return_value = "0"
    if isinstance(info, sgs100a.RohdeSchwarzSGS100AInfo):
        return sgs100a.RohdeSchwarzSGS100A(info.address, manager), session
    return mg3692.AnritsuMG3692(info.address, manager), session


@pytest.mark.parametrize(("info", "field", "low", "high"), LIMITS)
def test_settings_accept_only_values_within_limits(
    info: RfInfo, field: str, low: float, high: float
) -> None:
    for value in (low, high):
        assert getattr(info.with_updates(**{field: value}), field) == value
    for value in (
        math.nextafter(low, -math.inf),
        math.nextafter(high, math.inf),
        math.nan,
    ):
        with pytest.raises(ValidationError, match=field):
            info.with_updates(**{field: value})


@pytest.mark.parametrize(("info", "field", "low", "high"), LIMITS)
def test_setter_outside_limits_writes_nothing(
    info: RfInfo, field: str, low: float, high: float
) -> None:
    device, session = _connect(info)
    setter = device.set_frequency if field == "freq_Hz" else device.set_power
    for value in (low - 1.0, high + 1.0, math.nan):
        with pytest.raises(ValueError, match="outside expected range"):
            setter(value)
    session.write.assert_not_called()


@pytest.mark.parametrize("info", INFOS, ids=lambda info: info.type)
def test_setup_writes_frequency_and_power(info: RfInfo) -> None:
    device, session = _connect(info)
    device.setup(info.with_updates(freq_Hz=6e9, power_dBm=-10.0))
    written = " | ".join(call.args[0] for call in session.write.call_args_list)
    assert "FREQ 6000000000.00" in written
    assert "POW -10.00" in written


def test_mg3692_settings_require_a_frequency() -> None:
    with pytest.raises(ValidationError, match="freq_Hz"):
        mg3692.AnritsuMG3692Info.model_validate({"address": "RF::INSTR"})
