"""Exercise session connection and cancellation through public headless adapters."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import pytest
from zcu_tools.device import DeviceActivity
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler
from zcu_tools.gui.session.ports import ProgressEvent

from tests.gui._lifecycle_waits import manual_until
from tests.program._profiles import load_soccfg


class OwnerProgressTransport:
    """Post progress to the supplied owner, rejecting missing or repeated receivers."""

    def __init__(self, owner: ManualOwnerScheduler) -> None:
        self._owner = owner
        self._receiver: Callable[[ProgressEvent], None] | None = None

    def emit(self, event: ProgressEvent) -> None:
        receiver = self._receiver
        if receiver is None:
            raise RuntimeError("progress receiver is not installed")
        self._owner.post(lambda: receiver(event))

    def set_receiver(self, receiver: Callable[[ProgressEvent], None]) -> None:
        if self._receiver is not None:
            raise RuntimeError("progress receiver is already installed")
        self._receiver = receiver


class InMemoryDeviceRegistry:
    """Store named devices, delegating info/activity reads to the registered devices.

    Missing lookups raise KeyError; drop raises ValueError unless ignore_error is set.
    """

    def __init__(self) -> None:
        self._devices: dict[str, Any] = {}

    def register_device(self, name: str, device: Any) -> None:
        self._devices[name] = device

    def drop_device(self, name: str, *, ignore_error: bool = False) -> None:
        if name not in self._devices:
            if ignore_error:
                return
            raise ValueError(f"unknown device: {name}")
        del self._devices[name]

    def close_device(self, name: str) -> None:
        self.get_device(name).close()
        self.drop_device(name)

    def get_device(self, name: str) -> Any:
        return self._devices[name]

    def get_all_devices(self) -> dict[str, Any]:
        return dict(self._devices)

    def get_info(self, name: str) -> Any:
        return self.get_device(name).get_info()

    def activity_snapshot(self) -> dict[str, DeviceActivity]:
        return {name: device.activity for name, device in self._devices.items()}


def unexpected_driver_factory(type_name: str, address: str) -> Any:
    """Reject any real driver request with its type and address in the failure."""
    raise AssertionError(
        f"headless smoke unexpectedly requested {type_name} at {address}"
    )


# tolerated: Keep same-session success/cancel assertions and release/quiesce together.
def test_session_core_connects_and_cancels_on_owner_thread(  # noqa: PLR0915
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zcu_tools.device.fake import FakeDevice
    from zcu_tools.gui.event_bus import BaseEventBus, EventOrigin
    from zcu_tools.gui.session.adapters.thread_pool_background import (
        ThreadPoolBackgroundExecutor,
    )
    from zcu_tools.gui.session.events import (
        ConnectionFinishedPayload,
        GateChangedPayload,
    )
    from zcu_tools.gui.session.hardware_gate import RunBlocksHardwareGate
    from zcu_tools.gui.session.operation_handles import (
        OperationHandles,
        OperationOutcome,
    )
    from zcu_tools.gui.session.operation_runner import (
        BgResult,
        ExclusionRequest,
        OperationInfrastructure,
        OperationRunner,
        OperationSpec,
        SettleFn,
    )
    from zcu_tools.gui.session.services.build import build_session_services
    from zcu_tools.gui.session.services.connection import ConnectRemoteRequest
    from zcu_tools.gui.session.services.progress import ProgressService
    from zcu_tools.gui.session.state import (
        DeviceState,
        DeviceStatus,
        SessionPreferences,
        SessionState,
    )
    from zcu_tools.gui.session.types import SessionEnv
    from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

    owner_id = threading.get_ident()
    owner = ManualOwnerScheduler()

    def pump_until(predicate: Callable[[], bool]) -> None:
        manual_until(owner, predicate)

    state = SessionState(
        SessionEnv(
            parameters=None,
            soc=None,
            soccfg=None,
        )
    )
    bus = BaseEventBus()
    gate = RunBlocksHardwareGate(run_kind="run", bus=bus)
    handles = OperationHandles()
    progress = ProgressService(OwnerProgressTransport(owner))
    background = ThreadPoolBackgroundExecutor(owner, max_pool_workers=2)

    releases: list[threading.Event] = []

    def quiesce_background() -> None:
        for release in releases:
            release.set()
        # Accepted workers post terminal delivery; pumping also handles failed assertions.
        manual_until(owner, lambda: background.quiesce(timeout=30))
        assert background.quiesce(timeout=30)

    request.addfinalizer(quiesce_background)
    runner = OperationRunner(gate, handles, progress, background, bus)
    registry = InMemoryDeviceRegistry()
    fake_flux = FakeDevice(fast_mode=True)
    registry.register_device("fake_flux", fake_flux)
    state.put_device(
        DeviceState(
            name="fake_flux",
            type_name="FakeDevice",
            address="none",
            status=DeviceStatus.CONNECTED,
            remember=True,
            info=fake_flux.get_info(),
        )
    )
    session = build_session_services(
        state=state,
        bus=bus,
        operations=OperationInfrastructure(
            gate=gate,
            background=background,
            runner=runner,
            handles=handles,
        ),
        progress=progress,
        driver_factory=unexpected_driver_factory,
        device_registry=registry,
        bind_assets=ArbWaveformDatabase.info_at,
    )

    gate_events: list[tuple[int, tuple[object, ...]]] = []
    bus.subscribe(
        GateChangedPayload,
        lambda payload: gate_events.append((threading.get_ident(), payload.active)),
    )
    terminal_threads: list[int] = []
    connection_events: list[ConnectionFinishedPayload] = []

    def record_connection(payload: ConnectionFinishedPayload) -> None:
        terminal_threads.append(threading.get_ident())
        connection_events.append(payload)

    bus.subscribe(ConnectionFinishedPayload, record_connection)
    worker_threads: list[int] = []

    import zcu_tools.qick_remote as remote
    from zcu_tools.simulators.environment import white_noise

    env = white_noise(load_soccfg(), std_adc=1.0, seed=None, routes=((0, 0),))
    monkeypatch.setattr(
        remote, "make_soc_proxy", lambda ip, port: (env.soc, env.soccfg)
    )
    success_token = session.soc_connection.start_connect(
        ConnectRemoteRequest(ip="192.0.2.1", port=8888)
    )
    assert handles.live_count() == 1
    assert handles.poll(success_token) is None
    assert len(gate.snapshot()) == 1
    assert gate.snapshot()[0].note == "connect SoC (remote)"
    pump_until(lambda: handles.poll(success_token) is not None)
    success_outcome = handles.poll(success_token)
    assert success_outcome is not None and success_outcome.status == "finished"
    assert session.soc_connection.has_soc()
    assert session.soc_connection.is_mock_soc()
    assert state.session_env.soc is not None
    assert state.session_env.soccfg is not None
    assert state.version.get("soc") == 1
    assert len(connection_events) == 1 and connection_events[0].success
    assert session.progress.bars_for_operation(success_token) == ()
    assert gate.snapshot() == ()

    cancel_requested = threading.Event()
    releases.append(cancel_requested)
    cancel_started = threading.Event()

    def cancel_work(factory: Any) -> str:
        worker_threads.append(threading.get_ident())
        bar = factory(desc="headless-cancel", total=1)
        bar.update()
        cancel_started.set()
        # stop() or the finalizer invokes the cancellation hook.
        if not cancel_requested.wait(timeout=30):
            raise TimeoutError("cancel hook was not called")
        return "cancelled"

    def cancel_terminal(result: BgResult, settle: SettleFn) -> None:
        terminal_threads.append(threading.get_ident())
        if not result.ok or result.result != "cancelled":
            raise AssertionError(f"unexpected cancel result: {result!r}")
        state.set_preferences(SessionPreferences(entry_name="cancelled"))
        settle(OperationOutcome("cancelled"))

    with bus.origin(EventOrigin(kind="user")):
        cancel_token = session.runner.begin(
            OperationSpec(
                exclusion=ExclusionRequest(
                    kind="run",
                    owner_id="cancel-owner",
                    note="headless cancel",
                ),
                owner_id="cancel-owner",
                wants_progress=True,
                cancel_hook=cancel_requested.set,
                work=cancel_work,
                run_in_pool=False,
                on_terminal=cancel_terminal,
            )
        )
    assert handles.live_count() == 1
    assert len(gate.snapshot()) == 1
    assert gate.snapshot()[0].note == "headless cancel"
    # The accepted cancellation worker signals after posting progress.
    assert cancel_started.wait(timeout=30)
    pump_until(lambda: bool(session.progress.bars_for_operation(cancel_token)))
    handles.stop(cancel_token, "headless stop")
    pump_until(lambda: handles.poll(cancel_token) is not None)

    cancel_outcome = handles.poll(cancel_token)
    assert cancel_outcome is not None and cancel_outcome.status == "cancelled"
    awaited = handles.await_outcome(cancel_token, timeout=0.0)
    assert awaited is not None and awaited.feedback == "headless stop"
    assert state.preferences.entry_name == "cancelled"
    assert session.progress.bars_for_operation(cancel_token) == ()
    assert gate.snapshot() == ()
    assert handles.live_count() == 0
    assert background.quiesce(timeout=30)

    assert terminal_threads == [owner_id, owner_id]
    assert worker_threads and all(thread_id != owner_id for thread_id in worker_threads)
    assert len(gate_events) == 4
    assert all(thread_id == owner_id for thread_id, _active in gate_events)
    assert [len(active) for _thread_id, active in gate_events] == [1, 0, 1, 0]
