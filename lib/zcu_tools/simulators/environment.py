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
    SimulationCallbacks,
    SimulationSoc,
)
from zcu_tools.simulate.boundary import (
    CancellationQuery,
    RoundRequest,
    RoundSignals,
)
from zcu_tools.simulate.white_noise import WhiteNoise

from ._warmup_process import WarmupStatus, start, wait


@dataclass(frozen=True)
class SimulationEnvironment:
    """A bound offline SoC, its compile profile and the drivers it still owns.

    devices manages drivers before transfer. GUI startup hands over the SoC with
    close as its release callback, then removes each successfully registered
    driver from devices. The GUI does not take over the manager. A failed
    handoff does not roll back earlier ones (ADR-0064 and ADR-0097).
    description is public, not model truth. Builders clean up construction
    failures before returning a bundle. Use start_warmup() to opt into shared
    background compilation. Explicitly addressed startup FakeDevices
    define the modeled addresses for create_device. Their
    identities live only in FakeDevice's process-wide class container; this
    environment retains only address metadata, not a second instance registry.
    soc is the bound offline SoC, and soccfg is its matching board configuration.
    The backend holds only process-local memory and OpenCL handles. When nothing
    references this environment, its soc or binding, Python's cyclic garbage
    collection reclaims the backend; process exit also does. For explicit
    release after acquisition drains, call close() for the backend and drivers
    still in devices. The optional _release_backend callback frees
    backend resources, not drivers. The optional _opencl_warmup_dimension is
    the retained state count to build OpenCL for, or None for CPU-only warmup.
    A backend that acquires resources visible outside the process registers its
    own finalizer instead of relying on close(). Mismatched soc and soccfg
    profiles raise ValueError at construction.
    """

    soc: SimulationSoc
    soccfg: QickConfig
    devices: DeviceManager
    description: str
    _release_backend: Callable[[], None] | None = field(default=None, repr=False)
    _opencl_warmup_dimension: int | None = field(default=None, repr=False)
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

    def start_warmup(self) -> None:
        """Start compilation in a background process and return without waiting.

        Only the first call in this Python process has an effect, even across
        environments and threads. It also requests this environment's OpenCL
        builds, if configured; later dimensions still build on demand. Launch
        failures are logged and reported by wait_warmup rather than raised here.
        """
        start(self._opencl_warmup_dimension)

    def wait_warmup(
        self, cancel: CancellationQuery | None = None
    ) -> WarmupStatus | None:
        """Return the shared compiler's final status, or None if never started.

        With a read-only Stop query, raise simulate.boundary.Cancelled when
        Stop is seen during the wait. The compiler keeps running. Compilation
        failure is returned as a status, not raised. Acquire waits automatically;
        call this yourself before starting a timer that should exclude warmup.
        """
        return wait(cancel)

    def close(self) -> None:
        """Release the backend, then close every driver still in devices.

        Optional: without it, garbage collection or process exit reclaims the
        environment. Use it to free memory and OpenCL handles at a chosen point,
        for example before rebuilding a large model in the same process. It does
        not wait for or stop background compilation or cancel acquisition.
        Call it only after acquisition has finished and do not acquire again.
        Drivers in devices are closed even if backend release fails.
        A device close failure propagates as DeviceManager.close_all_devices
        reports it, with any backend error as its __context__; otherwise a
        backend error propagates. GUI startup passes this as the SoC release
        after moving GUI-registered drivers out of devices (ADR-0064).
        """
        try:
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
        source.snapshot,
        execute,
        backend_version="white_noise-v2",
        seed=seed,
        callbacks=SimulationCallbacks(wait_ready=wait),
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
