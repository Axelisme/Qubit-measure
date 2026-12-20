from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Literal, override

from .base import BaseDevice, BaseDeviceInfo, device_operation

if TYPE_CHECKING:
    from pyvisa import ResourceManager

STATUS_MAP: dict[Literal["on", "off"], str] = {"on": "1", "off": "0"}
MIN_POWER_DBM = -120.0  # inclusive setting limit
MAX_POWER_DBM = 25.0  # inclusive setting limit


STATUS_MAP_INV: dict[str, Literal["on", "off"]] = {v: k for k, v in STATUS_MAP.items()}


class RohdeSchwarzSGS100AInfo(BaseDeviceInfo):
    type: Literal["RohdeSchwarzSGS100A"] = "RohdeSchwarzSGS100A"
    output: Literal["on", "off"] = "off"
    IQ: Literal["on", "off"] = "off"
    freq_Hz: float = 1e9
    power_dBm: float = -120.0


class RohdeSchwarzSGS100A(BaseDevice[RohdeSchwarzSGS100AInfo]):
    info_model = RohdeSchwarzSGS100AInfo

    def __init__(self, address: str, rm: ResourceManager) -> None:
        super().__init__(address, rm)

    def get_output(self) -> Literal["on", "off"]:
        return STATUS_MAP_INV[self.query(":OUTPut?")]

    @device_operation
    def set_output(self, status: Literal["on", "off"]) -> None:
        self.write(f":OUTPut {STATUS_MAP[status]}")

    # Turn on output
    @device_operation
    def output_on(self) -> None:
        self.set_output("on")

    # Turn off output
    @device_operation
    def output_off(self) -> None:
        self.set_output("off")

    # ==========================================================================#

    def get_IQ_state(self) -> Literal["on", "off"]:
        return STATUS_MAP_INV[self.query(":IQ:STAT?")]

    @device_operation
    def set_IQ_state(self, state: Literal["on", "off"]) -> None:
        self.write(f":IQ:STAT {STATUS_MAP[state]}")

    @device_operation
    def IQ_on(self) -> None:
        self.set_IQ_state("on")

    @device_operation
    def IQ_off(self) -> None:
        self.set_IQ_state("off")

    # ==========================================================================#

    def get_frequency(self) -> float:
        return float(self.query("SOUR:FREQ?"))

    @device_operation
    def set_frequency(self, freq_Hz: float) -> float:
        if not (1e6 <= freq_Hz <= 20e9):
            raise ValueError(
                f"Frequency {freq_Hz} Hz is outside expected range (1e6, 20e9)"
            )
        self.write(f":SOUR:FREQ {freq_Hz:.2f}")
        return self.get_frequency()

    # ==========================================================================#

    def get_power(self) -> float:
        return float(self.query("SOUR:POW:POW?"))

    def _check_power(self, power_dBm: float) -> None:
        if not (MIN_POWER_DBM <= power_dBm <= MAX_POWER_DBM):
            raise ValueError(
                f"Power {power_dBm} dBm is outside expected range "
                f"[{MIN_POWER_DBM}, {MAX_POWER_DBM}]"
            )

    @device_operation
    def set_power(self, power_dBm: float) -> float:
        """Set RF power in dBm, rounded to 0.01 dBm, and return the readback.

        ValueError rejects values outside MIN_POWER_DBM to MAX_POWER_DBM before I/O.
        """
        self._check_power(power_dBm)
        self.write(f":SOUR:POW:POW {power_dBm:.2f}")
        return self.get_power()

    # ==========================================================================#

    @override
    def _setup(
        self,
        cfg: RohdeSchwarzSGS100AInfo,
        *,
        progress: bool = True,
        stop_event: threading.Event | None = None,
    ) -> None:
        # Reject the power before the first write, so a bad value changes nothing.
        self._check_power(cfg.power_dBm)
        self.set_output(cfg.output)
        self.set_IQ_state(cfg.IQ)
        self.set_frequency(cfg.freq_Hz)
        self.set_power(cfg.power_dBm)

    def get_info(self) -> RohdeSchwarzSGS100AInfo:
        return RohdeSchwarzSGS100AInfo(
            address=self.address,
            output=self.get_output(),
            IQ=self.get_IQ_state(),
            freq_Hz=self.get_frequency(),
            power_dBm=self.get_power(),
        )
