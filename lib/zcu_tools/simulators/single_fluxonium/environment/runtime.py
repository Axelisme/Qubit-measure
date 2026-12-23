"""Single-fluxonium acquisition with complete timelines and single-cavity ADC."""

import logging
from collections.abc import Collection, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from math import prod
from pathlib import Path
from time import monotonic
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from qick import QickConfig

from zcu_tools.device import DeviceManager, FakeDevice, FakeDeviceInfo
from zcu_tools.program.v2.simulation import (
    AcquireOutcome,
    IntegratedRound,
    SimulationBinding,
    SimulationCallbacks,
    SimulationSoc,
    SimulationTiming,
)
from zcu_tools.resources.simulation_schema import Receiver
from zcu_tools.simulate import routing
from zcu_tools.simulate.adc import ProjectionChain, ProjectionReadout
from zcu_tools.simulate.boundary import (
    ACQUISITION_RNG_VERSION,
    AcquireRequest,
    CancellationQuery,
    EnvironmentSnapshot,
    RoundRequest,
    RoundSignals,
    TimeBase,
    TimelineTemplate,
)
from zcu_tools.simulate.evolution import (
    SEGMENT_NUMERIC_VERSION,
    Basis,
    CaptureBuffer,
    DriveSource,
    Engine,
    PathDiagnostics,
)
from zcu_tools.simulate.fluxonium import (
    FluxoniumNoise,
    SingleFluxoniumModel,
)
from zcu_tools.simulators import _warmup_process
from zcu_tools.simulators.capture import AcquireCaptureSettings
from zcu_tools.simulators.environment import SimulationEnvironment
from zcu_tools.simulators.preparation_cache import (
    PREPARATION_CACHE_BYTES,
    PreparationCache,
)
from zcu_tools.simulators.readout_limits import ReadoutPhotonWarnings
from zcu_tools.simulators.single_fluxonium.config import (
    load_single_fluxonium,
    parse_single_fluxonium,
)
from zcu_tools.simulators.single_fluxonium.config.schema import SingleFluxoniumSettings
from zcu_tools.simulators.single_fluxonium.environment._mist import CavityMist
from zcu_tools.simulators.single_fluxonium.environment.acquire import (
    SingleFluxoniumAcquire,
    SingleFluxoniumPreparation,
)
from zcu_tools.simulators.single_fluxonium.environment.drift import CoherenceDrift
from zcu_tools.simulators.single_fluxonium.environment.numeric import (
    SingleFluxoniumFacts,
    build_structure,
    dc_flux,
)
from zcu_tools.simulators.single_fluxonium.environment.projection import (
    ProjectionEvolution,
    ProjectionRunner,
)
from zcu_tools.simulators.single_fluxonium.environment.readout import (
    ReadoutLimitPolicy,
    ReadoutPreset,
    dispersive_resonator,
    observe_photon_limits,
    photon_limits,
    prepare_receivers,
    readout_limit_policy,
    readout_model,
    terminal_populations,
)
from zcu_tools.simulators.single_fluxonium.environment.template import (
    SingleFluxoniumPlan,
    plan_template,
    template_batch_digest,
    template_digest,
    validate_readout_layout,
)
from zcu_tools.simulators.telemetry import RoutingTelemetry, sum_stage_seconds
from zcu_tools.utils.clock import ExperimentClock

_BACKEND_VERSION = "single-fluxonium-chain-v2"


def _build_facts(
    settings: SingleFluxoniumSettings,
    model: SingleFluxoniumModel,
    history: routing.RoutingHistory | None,
) -> SingleFluxoniumFacts:
    qubit = settings.chip.qubit
    charge = model.charge_operator()
    drives = tuple(
        DriveSource(
            line.name,
            line.charge_drive_ghz_per_gain.real * charge,
            -line.charge_drive_ghz_per_gain.imag * charge,
        )
        for line in settings.drive_lines.values()
    )
    noise = FluxoniumNoise(qubit.q_cap, qubit.q_ind, qubit.xqp, qubit.aphi)
    resonator = dispersive_resonator(settings)
    source = model.model_source(
        drives,
        noise=noise,
        resonator=resonator,
        slow_envelope_segments_per_period=settings.numerics.slow_envelope_segments_per_period,
        history=history,
    )
    try:
        return SingleFluxoniumFacts(
            model, source, readout_model(settings, model, source), noise, resonator
        )
    except Exception:
        source.close()
        raise


@dataclass(frozen=True)
class SingleFluxoniumPreflight:
    """Validated observation set for one source, with no evolution or ADC solve.

    request: complete same-cavity templates, including every receiver's triggers.
    snapshot: fixed native DC input used for planning and subsequent preparation.
    settings: exact source settings at validation; changing them invalidates this record.
    receivers: ordered calibrations, one per requested ADC, with unique ro_ch.
    plans: corresponding per-receiver template plans on the common logical event axis.
    Construct with SingleFluxoniumSource.preflight, then pass unchanged to
    prepare_readouts on that source. Borrowed request arrays must remain unchanged.
    """

    request: AcquireRequest
    snapshot: EnvironmentSnapshot
    settings: SingleFluxoniumSettings
    receivers: tuple[Receiver, ...]
    plans: tuple[tuple[SingleFluxoniumPlan, ...], ...]


@dataclass(frozen=True)
class SingleFluxoniumRuntimeOptions:
    """Execution resources selected at source construction, not during acquisition.

    engine: fresh exclusive Engine transferred to the source, closed by close().
        None creates an Engine(1).
    families: allowlist for evolution and reuse. None permits all families;
        unknown names raise when the source is constructed.
    history: borrowed routing history for every rebuilt ModelSource. None lets
        each ModelSource own its history. Clearing it invalidates preparation reuse.
    clock: shared environment ExperimentClock; source never closes/resets it.
        None creates a standalone clock. All qubits in an environment can share it.
    truth_log: private JSONL file path, or None for a fresh session directory
        under ~/.local/state/zcu-tools/simulation/single-fluxonium. Only enabled
        drift writes files. The source opens/closes each append; I/O errors propagate.
    readout_limit: assembly-owned cavity warning policy; None selects standalone R1.
    preparation_cache_bytes: nonnegative bytes that preparations, photon tables and
        ADC tables share; defaults to PREPARATION_CACHE_BYTES. Zero disables residency.
    """

    engine: Engine | None = None
    clock: ExperimentClock | None = None
    truth_log: Path | None = None
    history: routing.RoutingHistory | None = None
    families: Collection[str] | None = None
    readout_limit: ReadoutLimitPolicy | None = None
    preparation_cache_bytes: int = PREPARATION_CACHE_BYTES


class SingleFluxoniumSource:
    """Synchronous source with one snapshot's facts and one template-plan cache.

    settings is validated immutable single-fluxonium material. devices is the
    caller's manager with the named startup DC driver. Snapshots use that exact
    driver even after registry removal or rename; no driver is opened or reset.
    Full facts are keyed by settings, snapshot, backend and numeric version;
    loss-independent projections and eigensystems survive loss changes.
    Plan and preparation keys hash complete borrowed control/readout arrays and
    waveform samples/times, never array or template identity. Treat cached plans
    and preparations as read-only. No sampled result, RNG or identity is cached.
    preparation_cache is a zcu_tools.simulators.preparation_cache.PreparationCache
    holding noiseless preparations with routing facts across acquires. Changes
    to snapshot, settings, losses or numeric version, failed or cancelled builds,
    and close invalidate them. Its photon and ADC tables have content keys, so
    they stay until evicted or closed. Cache budgets do not bound process RSS.
    readout_kind selects one pulse or coherent mux tones per block on one cavity,
    without adding receivers, coupling or hardware routes. runtime=None uses the
    defaults in SingleFluxoniumRuntimeOptions. Serialize all calls; close releases
    model, plan and Engine resources, not caller devices.
    paths holds this acquire's Engine diagnostics, including spans completed
    before failures and zero-CPU reuse reports. model_wall_s counts the seconds
    spent building fixed-DC structure and loss-dependent models, not reusing them.
    evolve_wall_s counts Engine wall seconds, including projection prefixes and
    continuations. readout_wall_s counts sampling and, for each new preparation,
    the seconds outside the Engine from the cavity photon model through growing
    and reading MIST tables to ADC preparation. All three start at None, reset on
    begin_acquire and keep the seconds spent before a failure. Only
    finish_acquire writes optional telemetry, using
    the binding's AcquireOutcome. All evolves borrow the acquire's capture buffer
    (None when debug_capture is off). finish_acquire publishes capture before
    telemetry, even with telemetry disabled.
    """

    def __init__(
        self,
        settings: SingleFluxoniumSettings,
        devices: DeviceManager,
        *,
        readout_kind: Literal["pulse", "mux"] = "pulse",
        runtime: SingleFluxoniumRuntimeOptions | None = None,
    ) -> None:
        if readout_kind not in ("pulse", "mux"):
            raise ValueError("readout_kind must be pulse or mux")
        self._readout_kind: Literal["pulse", "mux"] = readout_kind
        self.settings = settings
        policy = settings.numerics.telemetry
        self.telemetry = (
            RoutingTelemetry(
                (Path(__file__).resolve().parents[5] / ".sim_telemetry")
                if policy.directory is None
                else policy.directory.resolve(),
                commit=policy.commit,
                dirty=policy.dirty,
            )
            if policy.enabled
            else None
        )
        self.paths: list[PathDiagnostics] = []
        self.model_wall_s: float | None = None
        self.evolve_wall_s: float | None = None
        self.readout_wall_s: float | None = None
        self.capture: CaptureBuffer | None = None
        """Current acquire recording; None when debug_capture is disabled."""
        self._capture_settings: AcquireCaptureSettings | None = None
        self.devices = devices
        runtime = SingleFluxoniumRuntimeOptions() if runtime is None else runtime
        self._readout_limit = runtime.readout_limit or readout_limit_policy(
            "single_fluxonium"
        )
        self._photon_warnings = ReadoutPhotonWarnings()
        self._photon_prepared_keys: set[bytes] = set()
        self._clock = ExperimentClock() if runtime.clock is None else runtime.clock
        self._truth_log = runtime.truth_log
        self._drift: CoherenceDrift | None = None
        self._effective_settings = settings
        self._pending_acquire = False
        self._families = routing.resolve_families(runtime.families)
        self.preparation_cache = PreparationCache[SingleFluxoniumPreparation](
            runtime.preparation_cache_bytes
        )
        self.engine = Engine(workers=1) if runtime.engine is None else runtime.engine
        self._history = runtime.history
        self._session: SingleFluxoniumAcquire | None = None
        self._source_device = devices.get_all_devices().get(
            settings.dc_bias.source.name
        )
        self._structure: SingleFluxoniumModel | None = None
        self._structure_key: bytes | None = None
        self._facts: SingleFluxoniumFacts | None = None
        self._facts_key: tuple[str, EnvironmentSnapshot, tuple[str, str]] | None = None
        self._plan: SingleFluxoniumPlan | None = None
        self._plan_key: (
            tuple[str, EnvironmentSnapshot, tuple[str, str], TimeBase, bytes] | None
        ) = None
        self._closed = False

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("single-fluxonium source is closed")

    @property
    def effective_settings(self) -> SingleFluxoniumSettings:
        """Current acquisition's frozen losses, or configured settings before begin.

        Reassigning settings discards the old effective values immediately;
        the next begin initializes drift from the new configuration. With drift
        disabled, this returns settings unchanged.
        """
        if self._drift is not None and self._drift.settings == self.settings:
            return self._effective_settings
        return self.settings

    def begin_acquire(self, *, seed: int | None = None) -> None:
        """Sample once at admission, before request construction or round snapshots.

        The binding calls this with its root seed; direct callers may omit seed
        to use numerics.seed. open_acquire consumes this pending preparation
        without another sample/log row. Repeated begin calls start new
        acquisitions, even if the prior call constructed no request. The clock
        is shared by the environment; first drift use starts at YAML losses.
        Errors, including truth-log I/O, propagate before a session is opened.
        """
        self._require_open()
        if self._session is not None:
            self._session.invalidate()
        if self.settings.drift is not None:
            if self._drift is None or self._drift.settings != self.settings:
                self._drift = CoherenceDrift(
                    self.settings,
                    seed=self.settings.numerics.seed if seed is None else seed,
                    truth_log=self._truth_log,
                )
            self._effective_settings = self._drift.sample(self._clock.now())
        self.paths.clear()
        self._photon_warnings.reset()
        self._photon_prepared_keys.clear()
        self.model_wall_s = self.evolve_wall_s = self.readout_wall_s = None
        self.capture = CaptureBuffer() if self.settings.numerics.debug_capture else None
        self._capture_settings = (
            None
            if self.capture is None
            else AcquireCaptureSettings(self.effective_settings)
        )
        self._pending_acquire = True

    def finish_acquire(self, outcome: AcquireOutcome) -> None:
        """Write one admitted acquire, including failure, from binding's outcome.

        Retires raw plans only for the matching current session. Uses captured
        attempts for points/rounds and accumulated Engine/ADC work.
        Writer failures warn once without changing the outcome. Disabled policy
        writes no telemetry. For debug capture, take round snapshots after
        begin_acquire. Publish the buffer before telemetry and include the
        successful basename or None in the summary. The binding is the sole
        authority for complete.
        """
        session = self._session
        if (
            session is not None
            and outcome.rounds
            and session.request is outcome.rounds[0].acquire
        ):
            session.retire_raw_plans()
        capture_settings = self._capture_settings
        self._capture_settings = None
        capture_file = None
        if self.capture is not None and capture_settings is not None:
            capture_file = capture_settings.write(self.capture, outcome)
        if self.telemetry is not None:
            self.telemetry.write(
                {
                    "points": prod(outcome.rounds[0].acquire.point_dims)
                    if outcome.rounds
                    else 0,
                    "acquire_id": outcome.acquire_id,
                    "rounds": len(outcome.rounds),
                    "wall_s": outcome.wall_s,
                    "compile_wall_s": outcome.compile_wall_s,
                    "materialize_wall_s": outcome.materialize_wall_s,
                    "model_wall_s": self.model_wall_s,
                    "evolve_wall_s": self.evolve_wall_s,
                    "readout_wall_s": self.readout_wall_s,
                    "complete": outcome.complete,
                    "extras": {},
                    "capture_file": capture_file,
                },
                paths=self.paths,
            )
        self.warn_photon_limits()

    def warn_photon_limits(self) -> None:
        """Emit and retire this cavity's aggregated warning at acquire end."""
        self._photon_warnings.warn()

    def snapshot(self) -> EnvironmentSnapshot:
        """Capture the bound driver's current value, not startup initial, in A/V.

        Return a single-fluxonium-v1 EnvironmentSnapshot with settings identity
        and exactly one (source name, native value) pair. Missing device, wrong
        fixed unit or nonfinite/out-of-limits values raise ValueError. A closed
        source raises RuntimeError. No device state is changed.
        """
        self._require_open()
        source = self.settings.dc_bias.source
        if self._source_device is None:
            raise ValueError("dc_bias.source: missing startup device")
        info = self._source_device.get_info()
        if not isinstance(info, FakeDeviceInfo) or info.value_unit != source.unit:
            raise ValueError("dc_bias.source.unit: fixed source unit mismatch")
        snapshot = EnvironmentSnapshot(
            "single-fluxonium-v1", self.identity, ((source.name, info.value),)
        )
        dc_flux(self.settings, snapshot)
        if self._capture_settings is not None:
            self._capture_settings.record(snapshot, self.effective_settings)
        return snapshot

    def _generation_key(
        self, snapshot: EnvironmentSnapshot
    ) -> tuple[str, EnvironmentSnapshot, tuple[str, str]]:
        return (
            self.effective_settings.model_dump_json(),
            snapshot,
            (_BACKEND_VERSION, SEGMENT_NUMERIC_VERSION),
        )

    def model_facts(self, snapshot: EnvironmentSnapshot) -> SingleFluxoniumFacts:
        """Return current-loss models with reusable loss-independent structure.

        snapshot follows snapshot()'s native-value contract, including limits.
        Loss changes discard full models, plans and preparation, but retain the
        fixed-DC projection and eigensystems. Other settings, DC values or numeric
        revisions discard structure too. Failed builds retain no partial facts.
        No density evolution, ADC response solve or random sampling runs.
        RuntimeError follows close; invalid DC raises ValueError.
        """
        self._require_open()
        key = self._generation_key(snapshot)
        structure_key = sha256(
            repr(
                (
                    self.effective_settings.model_dump_json(
                        exclude={
                            "chip": {"qubit": {"q_cap", "q_ind", "xqp", "aphi"}},
                            "drift": True,
                        }
                    ),
                    snapshot.version,
                    snapshot.values,
                    key[2],
                )
            ).encode()
        ).digest()
        if self._structure_key != structure_key:
            self._clear()
            self._structure = None
            self._structure_key = None
            with self._modeling():
                self._structure = build_structure(self.effective_settings, snapshot)
            self._structure_key = structure_key
        if self._facts is None or self._facts_key != key:
            self._clear()
            if self._structure is None:
                raise RuntimeError("single-fluxonium structure is unavailable")
            with self._modeling():
                self._facts = _build_facts(
                    self.effective_settings, self._structure, self._history
                )
            self._facts_key = key
        return self._facts

    def plan_template(
        self,
        snapshot: EnvironmentSnapshot,
        template: TimelineTemplate,
        *,
        time_base: TimeBase,
    ) -> SingleFluxoniumPlan:
        """Plan one complete template, reusing only its exact current content.

        Inputs/outputs and ValueError conditions follow template.plan_template.
        time_base is the request's tick clock and participates in the cache key.
        The snapshot/settings/numeric key and SHA256 of every current array and
        waveform sample/time select one resident plan; borrowed arrays are reread
        on every lookup. No physical facts need to be built for planning alone.
        This method does not evolve or acquire. RuntimeError follows close.
        """
        self._require_open()
        generation = self._generation_key(snapshot)
        if self._facts_key is not None and self._facts_key != generation:
            self._clear()
        key = (*generation, time_base, template_digest(template))
        if self._plan is None or self._plan_key != key:
            self._plan = None
            self._plan_key = None
            self._plan = plan_template(
                self.settings,
                snapshot,
                template,
                time_base=time_base,
                readout_kind=self._readout_kind,
            )
            self._plan_key = key
        return self._plan

    @property
    def identity(self) -> str:
        """SHA256 of current effective settings, recorded in round snapshots.

        Reassigning .settings changes this identity and invalidates preparation
        keys on the next call. The startup driver object remains unchanged.
        """
        return sha256(self.effective_settings.model_dump_json().encode()).hexdigest()

    def preflight(
        self,
        request: AcquireRequest,
        snapshot: EnvironmentSnapshot,
        *,
        receivers: tuple[Receiver, ...] | None = None,
    ) -> SingleFluxoniumPreflight:
        """Validate every ADC/template before any evolution or sampling.

        request contains all observations of this physical source, not an ADC
        subset. receivers supplies each ADC calibration exactly once in request
        order; None selects the configured standalone receiver. Every template
        must contain that same receiver set. Classification uses all triggers;
        each ADC may omit events, including terminal. Its per-event grid counts
        must agree across templates. Layout conflicts name ADC and templates.
        Empty templates, receiver mismatch or unbound event generators
        raise ValueError. No model construction,
        density propagation or ADC solve runs.
        Treat returned plans as read-only. Keep request arrays unchanged until
        prepare_readouts returns. Closed sources raise RuntimeError.
        """
        self._require_open()
        receivers = (self.settings.readout.adc,) if receivers is None else receivers
        channels = tuple(receiver.ro_ch for receiver in receivers)
        if not request.templates or not channels or len(set(channels)) != len(channels):
            raise ValueError("single fluxonium requires templates and unique receivers")
        if tuple(window.channel for window in request.readouts) != channels or any(
            tuple(window.channel for window in template.readouts) != channels
            for template in request.templates
        ):
            raise ValueError(
                "single fluxonium requires the complete calibrated receiver set"
            )
        delays = {receiver.ro_ch: receiver.time_of_flight_ns for receiver in receivers}
        observations = []
        for receiver in receivers:
            settings = self.settings.model_copy(
                update={
                    "readout": self.settings.readout.model_copy(
                        update={"adc": receiver}
                    )
                }
            )
            plans = tuple(
                plan_template(
                    settings,
                    snapshot,
                    template,
                    readout_kind=self._readout_kind,
                    receiver_delays_ns=delays,
                    time_base=request.time_base,
                )
                for template in request.templates
            )
            try:
                validate_readout_layout(plans)
            except ValueError as error:
                raise ValueError(f"ADC {receiver.ro_ch}: {error}") from error
            observations.append(plans)
        return SingleFluxoniumPreflight(
            request, snapshot, self.settings, receivers, tuple(observations)
        )

    def prepare(
        self,
        request: AcquireRequest,
        snapshot: EnvironmentSnapshot,
        *,
        cancel: CancellationQuery | None = None,
    ) -> SingleFluxoniumPreparation:
        """Prepare the configured standalone ADC through the complete-set owner.

        request must contain only the configured receiver. See preflight for
        layout validation and prepare_readouts for evolution/pruning semantics.
        Repeated unchanged requests return the same retained preparation.
        """
        return self.prepare_readouts(self.preflight(request, snapshot), cancel=cancel)

    def _observe_photon_limits(
        self,
        facts: SingleFluxoniumFacts,
        validated: SingleFluxoniumPreflight,
        start_populations: tuple[NDArray[np.float64], ...],
        key: bytes,
    ) -> None:
        limits = photon_limits(
            self._readout_limit, self.effective_settings, facts.model, facts.readout
        )
        if limits is not None:
            observe_photon_limits(
                self._photon_warnings, limits, validated.plans[0], start_populations
            )
        self._photon_prepared_keys.add(key)

    @contextmanager
    def _modeling(self) -> Generator[None]:
        """Charge this scope to model_wall_s, even if the build fails."""
        started = monotonic()
        try:
            yield
        finally:
            self.model_wall_s = (self.model_wall_s or 0.0) + (monotonic() - started)

    @contextmanager
    def _reading(self) -> Generator[None]:
        """Charge this scope to readout_wall_s, less the evolution timed inside it."""
        started, evolved = monotonic(), self.evolve_wall_s or 0.0
        try:
            yield
        finally:
            evolving = (self.evolve_wall_s or 0.0) - evolved
            self.readout_wall_s = (self.readout_wall_s or 0.0) + (
                monotonic() - started - evolving
            )

    def _preparation_key(
        self, validated: SingleFluxoniumPreflight, points: NDArray[np.int64] | None
    ) -> bytes:
        request = validated.request
        return template_batch_digest(
            repr(
                (
                    self._facts_key,
                    request.time_base,
                    request.point_dims,
                    request.loop_dims,
                    request.avg_level,
                    request.mode,
                    request.reps,
                    request.readouts,
                    validated.receivers,
                )
            ).encode(),
            request.templates,
            suffix=b"" if points is None else points.tobytes(),
        )

    def _reuse_preparation(
        self,
        key: bytes,
        facts: SingleFluxoniumFacts,
        validated: SingleFluxoniumPreflight,
        cancel: CancellationQuery | None,
    ) -> SingleFluxoniumPreparation | None:
        previous = self.preparation_cache.get(key)
        if previous is None or not routing.reuse(
            facts.source, previous.routing_facts, families=self._families, cancel=cancel
        ):
            return None
        previous.paths.warn_exceeded()
        self.paths.append(previous.paths.for_reuse(telemetry=True))
        if key not in self._photon_prepared_keys:
            self._observe_photon_limits(
                facts, validated, previous.start_populations, key
            )
        return previous

    def _project(
        self,
        validated: SingleFluxoniumPreflight,
        facts: SingleFluxoniumFacts,
        basis: Basis,
        mist: CavityMist,
        cancel: CancellationQuery | None,
    ) -> ProjectionEvolution:
        runner = ProjectionRunner(
            self.engine,
            facts.source,
            basis,
            self.settings.numerics.projection_prune_floor,
            cancel,
            capture=self.capture,
        )
        try:
            return runner.prepare(
                validated.plans[0],
                validated.request.point_dims,
                dc_flux=np.array([facts.model.dc_flux]),
                mist=mist,
                families=self._families,
            )
        finally:
            self.evolve_wall_s = sum_stage_seconds(
                (self.evolve_wall_s, runner.evolve_wall_s)
            )
            self.paths.extend(runner.paths)

    def prepare_readouts(
        self,
        validated: SingleFluxoniumPreflight,
        *,
        cancel: CancellationQuery | None = None,
        points: NDArray[np.int64] | None = None,
    ) -> SingleFluxoniumPreparation:
        """Prepare all validated ADCs with one common projection chain.

        Pass unchanged preflight for the admitted request, current settings and
        matching DC snapshot. Receivers share physical paths, not calibration,
        read columns or noise. Preflight raises ValueError for conflicting event/grid
        layouts. Untriggered tones contribute MIST without an ADC event.
        Changed settings raise ValueError; a closed source raises RuntimeError.

        Triggered nonterminal reads project onto rank-1 DC states. Intervals
        include both DC jumps and photon transfers before control onset.
        Evolve states at or above
        numerics.projection_prune_floor. Below that floor the controlled part
        uses identity rows. The chain and diagnostics do not enumerate histories.

        Cache keys cover complete templates, layout, mode, reps, calibration,
        settings, snapshot and numeric versions. Residual field warnings are issued
        once for each new preparation, not repeated on hits. points is an int64
        array mapping request rows to acquire indices, or None for request indices.
        Invalid shape or dtype raises ValueError without clearing the cache. cancel
        is a read-only query, or None; when observed during route validation or
        evolution it raises Cancelled. Preparation failures clear the cache and
        propagate without partial results.
        """
        self._require_open()
        request, snapshot = validated.request, validated.snapshot
        if points is not None and (
            points.dtype != np.int64 or points.shape != (prod(request.point_dims),)
        ):
            raise ValueError("points must provide one int64 index per request point")
        if validated.settings != self.settings:
            raise ValueError("preflight settings changed before preparation")
        try:
            facts = self.model_facts(snapshot)
            key = self._preparation_key(validated, points)
            if (
                previous := self._reuse_preparation(key, facts, validated, cancel)
            ) is not None:
                return previous
            self.retire_raw_plans()
            plans = validated.plans[0]
            dc = facts.source.model((0,))
            basis = Basis(dc.identity, facts.readout.state_labels, dc.eigenvectors)
            diagnostics = None
            with self._reading():
                mist = CavityMist(
                    facts,
                    self.preparation_cache.photon_tables.table(facts.photon_model),
                    validated.receivers,
                    validated.plans,
                    cancel,
                )
                if any(
                    any(plan.projective_reads) or any(plan.cavity_drives)
                    for plan in plans
                ):
                    projected = self._project(validated, facts, basis, mist, cancel)
                    readout, starts = projected.readout, projected.start_populations
                    paths, routing_facts = projected.paths, projected.routing_facts
                    diagnostics = projected.diagnostics if readout.transitions else None
                    probabilities = projected.terminal_populations()
                else:
                    started = monotonic()
                    try:
                        evolved = routing.evolve(
                            self.engine,
                            facts.source,
                            tuple(plan.batch for plan in plans),
                            families=self._families,
                            cancel=cancel,
                            telemetry=True,
                            capture=self.capture,
                        )
                    finally:
                        self.evolve_wall_s = (self.evolve_wall_s or 0.0) + (
                            monotonic() - started
                        )
                    self.paths.append(evolved.paths)
                    routing_facts = evolved.routing_facts
                    probabilities = terminal_populations(
                        evolved, basis, request.point_dims
                    )
                    starts = mist.apply_terminal(probabilities)
                    readout, paths = (
                        ProjectionReadout.unprojected(probabilities),
                        evolved.paths,
                    )
                if isinstance(readout, ProjectionChain) and not readout.transitions:
                    readout = ProjectionReadout.unprojected(probabilities)
                probabilities.setflags(write=False)
                channels, raw = prepare_receivers(
                    self.settings,
                    facts.readout,
                    tuple(zip(validated.receivers, validated.plans, strict=True)),
                    request,
                    readout,
                    points=points,
                )
            self._observe_photon_limits(facts, validated, starts, key)
            prepared = SingleFluxoniumPreparation(
                probabilities, channels, raw, paths, starts, routing_facts, diagnostics
            )
            self.preparation_cache.put(key, prepared)
            return prepared
        except Exception:
            self._discard_preparation()
            raise

    def open_acquire(self, request: AcquireRequest) -> SingleFluxoniumAcquire:
        """Start a request, invalidating the previous session and freezing losses.

        Missing templates or a version other than ACQUISITION_RNG_VERSION
        raise ValueError before numeric execution. Closed sources raise RuntimeError.
        Consume a pending begin_acquire once, or sample drift and write truth.
        Points and rounds share these losses, independent of the sampling RNG.
        The binding serializes calls and owns Stop.
        """
        self._require_open()
        if not request.templates:
            raise ValueError("single fluxonium requires timeline templates")
        if request.rng_version != ACQUISITION_RNG_VERSION:
            raise ValueError("single-fluxonium RNG version mismatch")
        if not self._pending_acquire:
            self.begin_acquire()
        self._pending_acquire = False
        if self._session is not None:
            self._session.invalidate()
        self._session = SingleFluxoniumAcquire(self, request)
        return self._session

    def execute(self, request: RoundRequest) -> IntegratedRound | RoundSignals:
        """Execute detached round inputs with fresh round RNG and deferred raw.

        Reuses the active session only for the identical request object. A new
        request invalidates the old session. No backend work is repeated when
        consumers later request raw. Numeric and ADC failures propagate.
        """
        self._require_open()
        if self._session is None or self._session.request is not request.acquire:
            self.open_acquire(request.acquire)
        if self._session is None:
            raise RuntimeError("single-fluxonium acquire was not opened")
        return self._session.sample_round(
            request.snapshot, request.index, cancel=request.cancel
        )

    def retire_raw_plans(self) -> None:
        """Drop the current session's raw plans without affecting diagnostics."""
        if self._session is not None:
            self._session.retire_raw_plans()

    def _discard_preparation(self) -> None:
        self.retire_raw_plans()
        self.preparation_cache.clear()

    def _clear(self) -> None:
        self._discard_preparation()
        if self._facts is not None:
            self._facts.source.close()
        self._facts = None
        self._facts_key = None
        self._plan = None
        self._plan_key = None

    def close(self) -> None:
        """Release facts/plan caches and reject future use; idempotent, no device I/O.

        Call only after concurrent work has drained. The caller still owns driver
        cleanup. Already returned immutable numeric inputs remain usable.
        """
        if self._session is not None:
            self._session.invalidate()
        self._clear()
        self.preparation_cache.max_bytes = 0
        self._structure = None
        self._structure_key = None
        self.engine.close()
        self._closed = True


def single_fluxonium(  # noqa: PLR0913  # tolerated: independent optional inputs have distinct owners; grouping any two adds a single-caller class
    configuration: SingleFluxoniumSettings | str | Path,
    *,
    soccfg: QickConfig,
    workers: int = 1,
    time_scale: float | None = None,
    clock: ExperimentClock | None = None,
    truth_log: Path | None = None,
    history: routing.RoutingHistory | None = None,
    families: Collection[str] | None = None,
    readout_preset: ReadoutPreset = "single_fluxonium",
) -> SimulationEnvironment:
    """Assemble one DC driver and a bound mock SoC, without acquiring or warmup.

    configuration is validated settings or a physical YAML path, relative to cwd.
    soccfg is the required caller-owned QICK compile profile built from independent
    board YAML. It must include the configured drive/readout channels; this builder
    does not infer board capabilities or channel counts from physical wiring.
    Startup applies initial once in fixed A/V units. See SimulationEnvironment
    for explicit close and transfer of the SoC and individual drivers to the GUI.
    Source models/plans remain lazy. Every configured microwave generator and
    the readout generator, plus the optional fast-flux generator, bind to the one ADC
    for transport admission. The planner still requires readout-generator ADC
    windows; transport routes do not enable microwave/fast-flux readout physics.
    The backend evolves complete timelines and uses one physical ADC cavity.
    readout_preset selects the R1 warning name and calibration at assembly.
    workers selects the Engine's parallel width across timelines (default 1).
    Values below 1 raise ValueError; construction starts no worker pool.
    time_scale paces each round at this multiple of its physical duration; zero never
    waits. None keeps numerics.time_scale. Negative or nonfinite raises ValueError.
    clock optionally injects a shared monotonic physical clock, otherwise a new
    clock is owned by this environment. truth_log selects a private JSONL file
    for enabled drift, defaulting to a new session under ~/.local/state/
    zcu-tools/simulation/single-fluxonium. No truth I/O occurs with drift off.
    history is borrowed by all model generations; clear() forces a fresh solve
    without resetting sampling or clocks. None keeps source-owned histories.
    families restricts every evolution span, including projective continuations;
    None uses all families. Unknown names raise at build; no applicable candidate
    raises at acquire without fallback or bypassing guards.
    Successful assembly is not MCP acceptance. No real hardware is opened.
    numerics.telemetry defaults to enabled and writes one bounded routing JSONL
    row per admitted acquire, including failures. directory=None selects project-root
    .sim_telemetry; relative paths resolve at construction. Writer failures warn
    once without changing results. Disabled policy suppresses writes.
    Invalid YAML/settings/profile/binding errors propagate. Builder failure closes
    its devices and preserves cleanup errors alongside the original failure.
    """
    settings = (
        parse_single_fluxonium(configuration)
        if isinstance(configuration, SingleFluxoniumSettings)
        else load_single_fluxonium(configuration)
    )
    scale = settings.numerics.time_scale if time_scale is None else time_scale
    sim_clock = ExperimentClock() if clock is None else clock
    timing = SimulationTiming(time_scale=scale, clock=sim_clock)
    families = routing.resolve_families(families)
    devices = DeviceManager()
    source: SingleFluxoniumSource | None = None
    try:
        dc = settings.dc_bias.source
        device = FakeDevice(address=dc.name, fast_mode=True, value_unit=dc.unit)
        devices.register_device(dc.name, device)
        device.setup(
            FakeDeviceInfo(
                address=device.address,
                value_unit=dc.unit,
                output="on",
                value=dc.initial,
                rampstep=dc.ramp_step,
            ),
            progress=False,
        )
        readout_limit = readout_limit_policy(readout_preset)
        source = SingleFluxoniumSource(
            settings,
            devices,
            runtime=SingleFluxoniumRuntimeOptions(
                engine=Engine(workers=workers),
                families=families,
                history=history,
                clock=sim_clock,
                truth_log=truth_log,
                readout_limit=readout_limit,
            ),
        )
        gens = (
            *(line.gen_ch for line in settings.drive_lines.values()),
            settings.readout.drive.gen_ch,
            *((settings.flux_line.gen_ch,) if settings.flux_line is not None else ()),
        )
        adc = settings.readout.adc.ro_ch
        finish_diagnostics = (
            source.telemetry is not None
            or settings.numerics.debug_capture
            or readout_limit.fractions is not None
        )

        def on_end(outcome: AcquireOutcome) -> None:
            source.retire_raw_plans()
            if finish_diagnostics:
                source.finish_acquire(outcome)

        binding = SimulationBinding(
            source.snapshot,
            source.execute,
            backend_version=_BACKEND_VERSION,
            seed=settings.numerics.seed,
            timing=timing,
            callbacks=SimulationCallbacks(
                wait_ready=_warmup_process.wait,
                on_begin=lambda: source.begin_acquire(seed=binding.root_seed),
                on_end=on_end,
                on_materialize=source.telemetry.write_materialize
                if source.telemetry is not None
                else None,
            ),
        )
        soc = SimulationSoc(soccfg, binding, routes=tuple((gen, adc) for gen in gens))
        return SimulationEnvironment(
            soc,
            soccfg,
            devices,
            "Single fluxonium with microwave control and one readout cavity",
            _release_backend=source.close,
        )
    except Exception as error:
        errors = [error]
        if source is not None:
            try:
                source.close()
            except Exception as backend_error:
                logging.exception("Single-fluxonium backend cleanup failed")
                errors.append(backend_error)
        try:
            devices.close_all_devices()
        except Exception as device_error:
            logging.exception("Single-fluxonium device cleanup failed")
            errors.append(device_error)
        if len(errors) > 1:
            raise ExceptionGroup(
                "single-fluxonium startup and cleanup failed", errors
            ) from error
        raise
