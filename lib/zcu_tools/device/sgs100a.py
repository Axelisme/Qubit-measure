from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Literal, override

from pydantic import Field

from .base import BaseDevice, BaseDeviceInfo, device_operation

if TYPE_CHECKING:
    from pyvisa import ResourceManager

STATUS_MAP: dict[Literal["on", "off"], str] = {"on": "1", "off": "0"}
# Inclusive setting limits, shared by Info validation and the setters.
MIN_FREQ_HZ = 1e6
MAX_FREQ_HZ = 20e9
MIN_POWER_DBM = -120.0
MAX_POWER_DBM = 25.0


STATUS_MAP_INV: dict[str, Literal["on", "off"]] = {v: k for k, v in STATUS_MAP.items()}


class RohdeSchwarzSGS100AInfo(BaseDeviceInfo):
    """Validated SGS100A setup and readback; out-of-limit values raise ValidationError."""

    type: Literal["RohdeSchwarzSGS100A"] = "RohdeSchwarzSGS100A"
    output: Literal["on", "off"] = "off"
    IQ: Literal["on", "off"] = "off"
    freq_Hz: float = Field(default=1e9, ge=MIN_FREQ_HZ, le=MAX_FREQ_HZ)
    power_dBm: float = Field(default=-120.0, ge=MIN_POWER_DBM, le=MAX_POWER_DBM)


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
        if not (MIN_FREQ_HZ <= freq_Hz <= MAX_FREQ_HZ):
            raise ValueError(
                f"Frequency {freq_Hz} Hz is outside expected range "
                f"[{MIN_FREQ_HZ}, {MAX_FREQ_HZ}]"
            )
        self.write(f":SOUR:FREQ {freq_Hz:.2f}")
        return self.get_frequency()

    # ==========================================================================#

    def get_power(self) -> float:
        return float(self.query("SOUR:POW:POW?"))

    @device_operation
    def set_power(self, power_dBm: float) -> float:
        """Set RF power in dBm, rounded to 0.01 dBm, and return the readback.

        ValueError rejects values outside MIN_POWER_DBM to MAX_POWER_DBM before I/O.
        """
        if not (MIN_POWER_DBM <= power_dBm <= MAX_POWER_DBM):
            raise ValueError(
                f"Power {power_dBm} dBm is outside expected range "
                f"[{MIN_POWER_DBM}, {MAX_POWER_DBM}]"
            )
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
