"""Explicit Python environments, shared by GUI startup and Notebook callers."""

import importlib.util
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from uuid import uuid4

from qick import QickConfig

from zcu_tools.device import DeviceManager, FakeDevice
from zcu_tools.program.v2.simulation import (
    IntegratedRound,
    SimulationBinding,
    SimulationSoc,
)
from zcu_tools.simulate.boundary import (
    RoundRequest,
    RoundSignals,
)
from zcu_tools.simulate.white_noise import WhiteNoise

from .warmup import EnvironmentWarmup, WarmupStatus


@dataclass(frozen=True)
class SimulationEnvironment:
    """Fully bound resources, reclaimed once no caller references them (ADR-0072).

    devices is the sole manager of its drivers. GUI injects this exact instance.
    description is public, not model truth.
    Builder failures must close their resources before raising; host installation
    failures close these devices, preserving both startup and cleanup exceptions.
    warmup optionally exposes process-shared numeric preparation; None disables
    startup work. It owns no live resources. Poll warmup.status for progress or
    call wait_ready before starting acquisition timing. Explicitly addressed
    startup FakeDevices define the modeled addresses for create_device. Their
    identities live only in FakeDevice's process-wide class container; this
    environment retains only address metadata, not a second instance registry.
    soc is the bound offline SoC, and soccfg is its matching board configuration.
    The backend holds only process-local memory and OpenCL handles. When nothing
    references this environment, its soc or binding, Python's cyclic garbage
    collection reclaims the backend; process exit also does. close() is optional
    and closes everything at once. The optional _release_backend callback frees
    backend resources, not drivers.
    A backend that acquires resources visible outside the process registers its
    own finalizer instead of relying on close().
    """

    soc: SimulationSoc
    soccfg: QickConfig
    devices: DeviceManager
    description: str
    warmup: EnvironmentWarmup | None = None
    _release_backend: Callable[[], None] | None = field(default=None, repr=False)
    _fake_addresses: frozenset[str] = field(init=False, repr=False)

    def create_device(self, type_name: str, address: str) -> FakeDevice:
        """Retrieve a modeled FakeDevice by its explicit address, without reset.

        Only type FakeDevice and an addressed startup source are supported.
        Unsupported type/address combinations raise ValueError, never open real
        hardware and never create an inert source. Returned identities retain
        settings and model bindings across disconnects and name changes. The
        caller owns registry admission; an already connected identity cannot be
        registered under a second name (ADR-0076).
        """
        if type_name != "FakeDevice" or address not in self._fake_addresses:
            raise ValueError(
                f"Simulation cannot bind device type {type_name!r} at {address!r}: "
                "use an explicitly addressed startup FakeDevice"
            )
        return FakeDevice(address=address)

    def wait_ready(self, timeout: float | None = None) -> WarmupStatus | None:
        """Wait before starting caller-owned acquisition timing.

        Return None when startup preparation is disabled, otherwise its terminal
        status. Failure is reported in the status and allows on-demand compiling.
        timeout is seconds or None; TimeoutError does not cancel preparation.
        warmup is the optional shared preparation controller; polling its status
        never blocks. The environment does not own a second worker or future.
        """
        return None if self.warmup is None else self.warmup.wait_ready(timeout)

    def close(self) -> None:
        """Close everything now: release the backend, then close every driver.

        Optional: without it, garbage collection or process exit reclaims the
        environment. Use it to free memory and OpenCL handles at a chosen point,
        for example before rebuilding a large model in the same process. It waits
        for startup preparation and does not cancel acquisition. Call it only
        after acquisition has finished; the environment accepts no acquisition
        afterwards. Drivers in devices are closed even if backend release fails.
        A device close failure propagates as DeviceManager.close_all_devices
        reports it, with any backend error as its __context__; otherwise a
        backend error propagates. GUI startup passes this as the SoC release
        after moving GUI-registered drivers out of devices (ADR-0064).
        """
        try:
            self.wait_ready()
            if self._release_backend is not None:
                self._release_backend()
        finally:
            self.devices.close_all_devices()

    def __post_init__(self) -> None:
        if self.soc.get_cfg() != self.soccfg.get_cfg():
            raise ValueError("environment soc and soccfg must use matching profiles")
        retained = FakeDevice.instance_addresses()
        object.__setattr__(
            self,
            "_fake_addresses",
            frozenset(
                device.address
                for device in self.devices.get_all_devices().values()
                if isinstance(device, FakeDevice)
                and device.address in retained
                and FakeDevice(address=device.address) is device
            ),
        )


def white_noise(
    soccfg: QickConfig,
    *,
    std_adc: float,
    seed: int | None,
    routes: tuple[tuple[int, int], ...] | Literal["all"],
) -> SimulationEnvironment:
    """Bind independent Gaussian ADC noise to the caller-provided QICK config.

    soccfg supplies channel capabilities and clocks, for example from
    program.load_soccfg with a caller-owned board YAML file. std_adc is the
    nonnegative per-sample ADC standard deviation. seed is an integer for
    reproducible acquisition or None for a fresh random root. All are required.
    routes is a tuple of (generator, ADC) integer pairs or "all" to connect
    every generator to every ADC in soccfg. Routes do not change the profile.
    No physical pulse response is modeled. Charge-drive requirements are accepted
    without validation: every generator produces only noise, so there is no
    physical line model or incorrect physical response from a role mismatch.
    Invalid amplitude/seed/routes raise.
    """
    source = WhiteNoise(std_adc)

    def execute(request: RoundRequest) -> IntegratedRound | RoundSignals:
        result = source.execute(request)
        if isinstance(result, RoundSignals):
            return result
        statistics, raw = result
        return IntegratedRound(statistics, raw)

    binding = SimulationBinding(
        source.snapshot, execute, backend_version="white_noise-v2", seed=seed
    )
    wiring = (
        tuple(
            (gen, adc)
            for gen in range(len(soccfg["gens"]))
            for adc in range(len(soccfg["readouts"]))
        )
        if routes == "all"
        else routes
    )
    soc = SimulationSoc(soccfg, binding, routes=wiring)
    return SimulationEnvironment(
        soc, soccfg, DeviceManager(), "white_noise: independent Gaussian ADC samples"
    )


def load_environment(path: str | Path) -> SimulationEnvironment:
    """Execute trusted Python once and invoke its zero-argument builder once.

    No sandbox, fallback, discovery, or hot reload. Builders own pre-return
    failures; the caller owns the returned manager even if installation fails.
    """
    spec = importlib.util.spec_from_file_location(
        f"_zcu_environment_{uuid4().hex}", Path(path).resolve()
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load environment: {path}")
    module = importlib.util.module_from_spec(spec)
    # Ordinary Python import identity is needed by postponed annotations and
    # dataclasses. Retain successful author modules for later type resolution.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        builder = getattr(module, "build_environment", None)
        if not callable(builder):
            raise TypeError("environment must define build_environment()")
        result = builder()
        if not isinstance(result, SimulationEnvironment):
            raise TypeError("build_environment() must return SimulationEnvironment")
        return result
    except Exception:
        del sys.modules[spec.name]
        raise
