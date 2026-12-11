"""Measure routing.evolve families, not program.acquire latency."""

from __future__ import annotations

import argparse
import logging
import os
import platform
import sys
from collections.abc import Callable, Generator, Mapping
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from time import perf_counter, process_time
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import (
    Engine,
    EvolutionResult,
    FrozenRecord,
    NoValidKernel,
    ReferenceResult,
    digest,
    read_scene_records,
)

from tools.family_pareto_cli import (
    DEFAULT_EVOLVE_TIMEOUT,
    parse_command,
    scenario_paths,
)
from tools.family_pareto_cli import tested_state as tested_state
from tools.family_pareto_inputs import (
    MULTITONE_PRICE_SCENES,
    Input,
    canonical_json,
    input_from_record,
)
from tools.family_pareto_reference import (
    ReferenceCache,
    load_references,
)
from tools.family_pareto_report import render_summary as render_summary
from tools.family_pareto_results import (
    ACCURACY_LIMIT,
    ALL_FAMILIES,
    DIRECTLY_RETAINED,
    EvolveTimeout,
    FamilyResult,
    InputResult,
    ModeResult,
    Refusal,
    Sample,
    density_error,
    dominance,
    timing_equivalents,
)
from tools.family_pareto_results import mode_error as _mode_error
from tools.family_pareto_storage import (
    indexed_scenes,
    missing_scene_command,
    scene_cache_directory,
    scene_index_paths,
)
from tools.family_pareto_worker import PolicyMonitor, run_policy_worker
from tools.simulator_measurement import Sample as MeasurementSample
from tools.simulator_measurement import Session, measure_modes


@dataclass(frozen=True)
class SelectedInput:
    """A selected numeric record, its tools declaration and metadata identity.

    input builds a fresh caller-owned Scene; close each Scene.source after use.
    record is the simulator-owned frozen input, including physical/oracle hashes.
    metadata_sha256 is computed by select_inputs with the public codec digest.
    No source or Engine is created by selection itself.
    """

    input: Input
    record: FrozenRecord
    metadata_sha256: str

    @property
    def identity(self) -> dict[str, str]:
        """Return the storage-independent report/handshake identity for this record."""
        return {
            "name": self.record.name,
            "physical_sha256": self.record.physical_sha256,
            "oracle_sha256": self.record.oracle_sha256,
            "metadata_sha256": self.metadata_sha256,
        }


# The Pareto decision set is separate from the shared scene inventory (ADR-0072).
PARETO_DEFAULT_NAMES = frozenset(
    {
        "idle_coherence",
        "carrier_sweep",
        "gain_sweep",
        "length_sweep",
        "idle_sweep",
        "gate_sequence",
        "simultaneous_drive",
        "shaped_gate_sequence",
        "overlapping_shaped_tones",
        "overlapping_constant_tones",
        "long_gate_sequence",
        "long_shaped_gate_sequence",
        "carrier_sweep_bias045",
        "gate_sequence_bias045",
        "random_gate_sequence",
        "random_shaped_gate_sequence",
        "kernel_single_constant",
        "kernel_single_sampled",
        "kernel_multitone_sampled",
        *MULTITONE_PRICE_SCENES,
        "multitone_gate_gaussian_n1",
        "multitone_gate_gaussian_n21",
        "multitone_gate_gaussian_n100",
        "multitone_gate_sampled_n1",
        "multitone_gate_sampled_n21",
        "multitone_gate_sampled_n100",
        "multitone_gate_drag_n1",
        "multitone_gate_drag_n21",
        "multitone_gate_drag_n100",
        "multitone_gate_flat_top_n1",
        "multitone_gate_flat_top_n21",
        "multitone_gate_flat_top_n100",
        "multitone_depth500_gaussian_min_pairs",
        "multitone_depth500_gaussian_max_pairs",
        "multitone_depth500_sampled_min_pairs",
        "multitone_depth500_sampled_max_pairs",
    }
)


def select_inputs(
    index: Path | None = None,
    scenario: str | None = None,
    *,
    scene_cache: Path | None = None,
) -> tuple[SelectedInput, ...]:
    """Select indexed numeric records and their storage-independent identity.

    index selects all rows of one index; None reads both tracked indexes. With
    neither index nor scenario, require and select PARETO_DEFAULT_NAMES before
    reading payloads. Missing required names raise ValueError. scene_cache is an
    absolute override of the versioned checkout scene library. All index names
    must be globally unique, even without a scenario. A scenario requires one
    match; unknown names list legal names and duplicates list source indexes.
    Only selected numeric files are read. Missing files list identity and the
    producer command; codec/metadata failures propagate. No references, Engine
    or source are created. Each input.build() creates a fresh caller-owned Scene;
    close its source after use. Identity excludes paths and file hashes.
    """
    entries = indexed_scenes(scene_index_paths(index))
    if scenario is not None:
        matches = [(path, entry) for path, entry in entries if entry.name == scenario]
        if not matches:
            legal = ", ".join(entry.name for _, entry in entries)
            raise ValueError(f"Unknown scenario: {scenario}. Legal names: {legal}")
        entries = tuple(matches)
    elif index is None:
        missing = PARETO_DEFAULT_NAMES - {entry.name for _, entry in entries}
        if missing:
            raise ValueError(
                f"Missing Pareto default scenarios: {', '.join(sorted(missing))}"
            )
        entries = tuple(
            (path, entry)
            for path, entry in entries
            if entry.name in PARETO_DEFAULT_NAMES
        )
    cache = scene_cache_directory(scene_cache)
    try:
        records = read_scene_records(cache, (entry for _, entry in entries))
    except FileNotFoundError as error:
        raise missing_scene_command(error, cache) from error
    return tuple(
        SelectedInput(input_from_record(record), record, digest(record.metadata))
        for record in records
    )


@dataclass
class EngineSession:
    """Adapter borrowed from the caller's context-managed fresh Engine session.

    evolve calls routing.evolve and returns its result; it must not perform
    setup/cleanup. clear_history clears that source's routing history, untimed.
    The owning context manager releases the source and Engine on exit.
    """

    evolve: Callable[[], EvolutionResult]
    clear_history: Callable[[], None]
    on_sample: Callable[[str, Sample | None], None] | None = None
    """Optional untimed observer after each sample; None sample marks a skipped mode."""
    initial_density: NDArray[np.complex128] | None = None
    """DC initial density (M,M); None skips only the no-evolution check."""
    watch_evolve: Callable[[], AbstractContextManager[None]] = nullcontext
    """Scope around each evolve, including warmups, outside sample clocks."""


SessionOpener = Callable[[], AbstractContextManager[EngineSession]]


@dataclass(frozen=True)
class _FamilyObservation:
    result: EvolutionResult
    density_error: float


def _inspect_evolution(
    session: EngineSession,
    reference: ReferenceResult,
    result: EvolutionResult,
) -> _FamilyObservation:
    oracle_error = density_error(result.densities, reference.density)
    if session.initial_density is not None:
        for point, actual, expected in zip(
            result.points, result.densities, reference.density, strict=True
        ):
            result_motion = density_error(actual, session.initial_density)
            reference_motion = density_error(expected, session.initial_density)
            if result_motion <= 1e-9 and reference_motion > ACCURACY_LIMIT:
                raise RuntimeError(
                    f"point {point}: result moved {result_motion:.1e} from the initial "
                    f"density while the reference moved {reference_motion:.3g}"
                )
    return _FamilyObservation(result, oracle_error)


def _family_sample(measured: MeasurementSample[_FamilyObservation]) -> Sample:
    result = measured.observation.result
    return Sample(
        measured.wall_seconds,
        measured.process_seconds,
        measured.observation.density_error,
        dict(result.paths.segments_by_kernel),
        routing=dict(result.paths.routing),
        family_cpu_s={
            name: report.actual_cpu_s for name, report in result.paths.routing.items()
        },
    )


def measure_family(
    open_session: SessionOpener,
    reference: ReferenceResult,
    *,
    wall_clock: Callable[[], float] = perf_counter,
    cpu_clock: Callable[[], float] = process_time,
) -> list[ModeResult]:
    """Measure prepared Engine sessions against a required independent reference.

    open_session returns a fresh owned EngineSession context per request; its
    context releases the source and Engine even on failure. reference contains
    density for the same ordered points. Floating-point second clocks default
    to perf_counter and whole-process process_time, and may validly read zero.
    The shared measure_modes owner controls sessions, warmups, history and clocks.
    It retains five samples per mode, or two total for a first sample above 60s.
    Density error, telemetry conversion and on_sample callbacks run untimed.
    With initial_density, a point staying within 1e-9 of that density while the
    reference moves beyond ACCURACY_LIMIT raises RuntimeError before recording.
    All setup/evolve/inspection/observer/cleanup failures propagate. Completed
    observer notifications remain available, but no partial list is returned.
    No process or disk-cache reset occurs here.
    """

    @contextmanager
    def prepared_session() -> Generator[Session[EvolutionResult, _FamilyObservation]]:
        with open_session() as session:

            def observed(
                mode: str, measured: MeasurementSample[_FamilyObservation] | None
            ) -> None:
                if session.on_sample is not None:
                    session.on_sample(
                        mode, None if measured is None else _family_sample(measured)
                    )

            yield Session(
                lambda _telemetry: session.evolve(),
                lambda result, _telemetry: _inspect_evolution(
                    session, reference, result
                ),
                session.clear_history,
                observed,
                session.watch_evolve,
            )

    measured_modes = measure_modes(
        prepared_session, wall_clock=wall_clock, process_clock=cpu_clock
    )
    return [
        ModeResult(
            mode.mode,
            [_family_sample(sample) for sample in mode.samples],
            median(s.wall_seconds for s in mode.samples) if mode.samples else None,
            median(s.process_seconds for s in mode.samples) if mode.samples else None,
            mode.unmeasured_reason,
        )
        for mode in measured_modes
    ]


def _policy_whitelist(item: Input, family: str) -> tuple[str, ...] | None:
    """Return None for default, otherwise target and companions deduplicated in order."""
    return (
        None
        if family == "default"
        else tuple(dict.fromkeys((family, *item.companions_for(family))))
    )


@contextmanager
def engine_session(item: Input, family: str) -> Generator[EngineSession]:
    """Own a fresh source/history and single-worker Engine for one family policy.

    'default' uses normal routing. Other names pin the target plus declared
    companions, preserving numerical admission. Construction, cleanup and clear are outside timers.
    """
    families = _policy_whitelist(item, family)
    with whitelist_session(item, families) as session:
        yield session


@contextmanager
def whitelist_session(
    item: Input,
    families: tuple[str, ...] | None,
    *,
    on_sample: Callable[[str, Sample | None], None] | None = None,
) -> Generator[EngineSession]:
    """Own a fresh source/history and evolve with exactly the supplied whitelist.

    None retains default routing. Unknown families and all numeric, evolve or
    cleanup failures propagate. Setup and cleanup remain outside timing.
    """
    allowed = routing.resolve_families(families)
    case = item.build()
    with closing(case.source), closing(Engine(1)) as engine:
        yield EngineSession(
            lambda: routing.evolve(
                engine,
                case.source,
                (case.batch,),
                families=allowed,
                budget=1e-3,
                telemetry=True,
            ),
            case.source.history.clear,
            on_sample,
            initial_density=case.source.initial_density,
        )


class _InitialRefusal(Exception):
    """A structured refusal from the first evolve, distinct from cleanup failures."""

    def __init__(self, refusal: NoValidKernel) -> None:
        super().__init__(str(refusal))
        self.refusal = refusal


class _InitialAccuracyRefusal(Exception):
    """A completed first evolve outside the checked Pareto admission set."""

    def __init__(self, failures: Mapping[str, int]) -> None:
        details = ", ".join(
            f"{name}: {count}" for name, count in sorted(failures.items())
        )
        super().__init__(f"accuracy guard failed ({details})")
        self.failures = dict(failures)


def _availability_opener(opener: SessionOpener) -> SessionOpener:
    first = True

    @contextmanager
    def checked_session() -> Generator[EngineSession]:
        with opener() as session:

            def evolve() -> EvolutionResult:
                nonlocal first
                initial, first = first, False
                try:
                    result = session.evolve()
                except NoValidKernel as error:
                    if initial:
                        raise _InitialRefusal(error) from error
                    raise
                if result.paths.guard_failed_by_family:
                    failure = _InitialAccuracyRefusal(
                        result.paths.guard_failed_by_family
                    )
                    if initial:
                        raise failure
                    raise RuntimeError(str(failure))
                return result

            yield replace(session, evolve=evolve)

    return checked_session


def _check_expected_route(
    sample: Sample, expected: dict[str, tuple[int, float]]
) -> None:
    observed = {
        name: (report.rows, report.duration_ns)
        for name, report in sample.routing.items()
        if report.rows
    }
    counts = {name: rows for name, (rows, _) in expected.items()}
    if sample.paths != counts or observed.keys() != expected.keys():
        raise RuntimeError(
            f"expected route {expected}, got paths {sample.paths} and work {observed}"
        )
    if any(
        observed[name][0] != rows
        or not isclose(observed[name][1], duration, rel_tol=1e-12, abs_tol=1e-9)
        for name, (rows, duration) in expected.items()
    ):
        raise RuntimeError(f"expected route {expected}, got work {observed}")


PolicyOpener = Callable[[Input, str], AbstractContextManager[EngineSession]]


def _empty_policy(item: Input, family: str) -> FamilyResult:
    return FamilyResult(
        family,
        None,
        None,
        [],
        expected_route=item.expected_routes.get(family, {})
        if family != "default"
        else {},
        attribution=(
            "default"
            if family == "default"
            else "target_and_companions"
            if item.companions_for(family)
            else "target"
        ),
        whitelist=_policy_whitelist(item, family),
    )


def measure_policy(
    item: Input,
    family: str,
    reference: ReferenceResult,
    *,
    opener: PolicyOpener = engine_session,
    wall_clock: Callable[[], float] = perf_counter,
    cpu_clock: Callable[[], float] = process_time,
) -> FamilyResult:
    """Measure a target plus named companions, or unrestricted default routing.

    The first timed evolve tests checked availability. A NoValidKernel preserves
    its first-group facts. A completed evolve with accuracy refusals records the
    failing family counts, without including the unadmitted solve in timings or
    comparisons. A companion-only refusal is companion_blocked; a target or
    default refusal is unavailable. All later evolve/setup/cleanup failures stop.
    Wall/process CPU describe this entire group, not isolated target speed.
    Oracle errors are measured across all retained samples. With a session's
    initial_density, RuntimeError rejects any point staying within 1e-9 of that
    density when the reference moves beyond ACCURACY_LIMIT. Runtime errors
    retain their identity and gain a note naming the scenario and family.
    """
    policy = _empty_policy(item, family)
    whitelist, expected = policy.whitelist, policy.expected_route
    checked_session = _availability_opener(lambda: opener(item, family))
    try:
        modes = measure_family(
            checked_session, reference, wall_clock=wall_clock, cpu_clock=cpu_clock
        )
    except _InitialAccuracyRefusal as error:
        companion_blocked = (
            family != "default"
            and family not in error.failures
            and any(name in error.failures for name in item.companions_for(family))
        )
        return replace(
            policy,
            unavailable=None if companion_blocked else str(error),
            companion_blocked=str(error) if companion_blocked else None,
            accuracy_guard_failures=error.failures,
        )
    except _InitialRefusal as error:
        refused = error.refusal
        companion_blocked = (
            family != "default"
            and family not in refused.attempted
            and any(name in refused.attempted for name in item.companions_for(family))
        )
        return replace(
            policy,
            unavailable=None if companion_blocked else str(refused),
            companion_blocked=str(refused) if companion_blocked else None,
            refusal=Refusal(
                refused.domain,
                refused.points,
                refused.segments,
                refused.attempted,
                {
                    name: "guard_or_precondition"
                    if name in refused.attempted
                    else "not_candidate"
                    for name in whitelist or ()
                },
            ),
        )
    except RuntimeError as error:
        error.add_note(f"scenario {item.name}, family {family}")
        raise
    paths = [sample.paths for mode in modes for sample in mode.samples]
    if family != "default" and any(
        set(path) != set(whitelist or ()) or any(count <= 0 for count in path.values())
        for path in paths
    ):
        raise RuntimeError(f"pinned {family} did not execute exclusively: {paths}")
    if family != "default" and item.expected_routes and not expected:
        raise RuntimeError(f"pinned {family} has no expected route declaration")
    if expected:
        for mode in modes:
            for sample in mode.samples:
                _check_expected_route(sample, expected)
    return replace(
        policy,
        error=max(_mode_error(mode) for mode in modes if mode.samples),
        modes=modes,
    )


def measure_fixed_group(
    item: Input,
    families: tuple[str, ...],
    reference: ReferenceResult,
    *,
    on_sample: Callable[[str, Sample | None], None] | None = None,
    watch_evolve: Callable[[], AbstractContextManager[None]] = nullcontext,
) -> FamilyResult:
    """Time the default route's observed family union as one fixed whitelist.

    The complete input, budget and three history modes match measure_policy.
    This is a group latency, never attributed to any one member or included
    among pinned-family dominance competitors. RuntimeError rejects a point
    staying within 1e-9 of its initial density while the reference moves beyond
    ACCURACY_LIMIT. Runtime errors gain scenario/fixed-group context; all
    failures propagate. on_sample observes retained samples or skipped modes;
    watch_evolve scopes every evolve outside the sample clocks.
    """

    @contextmanager
    def open_fixed() -> Generator[EngineSession]:
        with whitelist_session(item, families, on_sample=on_sample) as session:
            yield replace(session, watch_evolve=watch_evolve)

    try:
        modes = measure_family(open_fixed, reference)
    except RuntimeError as error:
        error.add_note(f"scenario {item.name}, family fixed_default_group {families}")
        raise
    return FamilyResult(
        "fixed_default_group",
        max(_mode_error(mode) for mode in modes if mode.samples),
        None,
        modes,
        attribution="fixed_family_group",
        whitelist=families,
    )


def _emit(
    progress: Callable[[dict[str, object]], None] | None, **event: object
) -> None:
    if progress is not None:
        progress(event)


def _sample_observer(
    progress: Callable[[dict[str, object]], None] | None,
    input_name: str,
    family: str,
) -> Callable[[str, Sample | None], None] | None:
    if progress is None:
        return None

    def observed(mode: str, sample: Sample | None) -> None:
        _emit(
            progress,
            event="mode_skipped" if sample is None else "sample",
            input=input_name,
            family=family,
            mode=mode,
            sample=None if sample is None else asdict(sample),
            reason="slow family not measured" if sample is None else None,
        )

    return observed


def _measure_policy_observed(
    item: Input,
    family: str,
    reference: ReferenceResult,
    opener: PolicyOpener,
    monitor: PolicyMonitor,
) -> FamilyResult:
    @contextmanager
    def open_observed(item: Input, family: str) -> Generator[EngineSession]:
        with opener(item, family) as session:
            yield replace(
                session,
                on_sample=_sample_observer(monitor.emit, item.name, family),
                watch_evolve=monitor.watch_evolve,
            )

    return measure_policy(item, family, reference, opener=open_observed)


def _measure_fixed_observed(
    item: Input,
    families: tuple[str, ...],
    reference: ReferenceResult,
    monitor: PolicyMonitor,
) -> FamilyResult:
    return measure_fixed_group(
        item,
        families,
        reference,
        on_sample=_sample_observer(monitor.emit, item.name, "fixed_default_group"),
        watch_evolve=monitor.watch_evolve,
    )


def _policy_data(result: FamilyResult) -> dict[str, object]:
    return {**asdict(result), "status": result.status}


def _row_data(row: InputResult) -> dict[str, object]:
    return {
        **asdict(row),
        "policies": [_policy_data(policy) for policy in row.policies],
        "fixed_default_group": (
            _policy_data(row.fixed_default_group) if row.fixed_default_group else None
        ),
    }


def _run_policy(
    item: Input,
    empty_result: FamilyResult,
    job: Callable[[PolicyMonitor], FamilyResult],
    seconds: float,
    progress: Callable[[dict[str, object]], None] | None,
) -> FamilyResult:
    family = empty_result.family
    _emit(progress, event="policy_start", input=item.name, family=family)
    outcome = run_policy_worker(job, seconds, progress)
    result = (
        replace(empty_result, timeout=outcome)
        if isinstance(outcome, EvolveTimeout)
        else outcome
    )
    _emit(
        progress,
        event="policy_result",
        input=item.name,
        family=family,
        result=_policy_data(result),
    )
    return result


def _new_journal(
    path: Path, start: dict[str, object]
) -> Callable[[dict[str, object]], None]:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(canonical_json(start) + "\n")

    def append(event: dict[str, object]) -> None:
        # Close after every event, outside timed evolve. A killed process leaves
        # prior complete lines usable; a torn final line is not a complete event.
        with path.open("a", encoding="utf-8") as handle:
            handle.write(canonical_json(event) + "\n")

    return append


def run_table(
    inputs: list[Input],
    families: tuple[str, ...] = ALL_FAMILIES,
    *,
    reference_cache: Path | ReferenceCache | None = None,
    opener: PolicyOpener = engine_session,
    progress: Callable[[dict[str, object]], None] | None = None,
    evolve_timeout: float = DEFAULT_EVOLVE_TIMEOUT,
) -> list[InputResult]:
    """Measure every family and default for each input, sharing identical oracles.

    Inputs stay in caller order. All references must load from reference_cache
    before any policy or Engine starts. Missing names and simulator cache keys
    are reported together. Equal physics shares one reference object, excluding
    only model identity. No solver runs and no cache entries are written.
    Each policy runs in a fresh child. Each evolve, including warmups, has a
    finite positive wall budget in seconds. An overrun discards that policy's
    samples and records timeout; an initial refusal is still a refusal; other
    failures stop the table. Input builders and the session opener must be
    pickleable. The opener owns each pinned or default session in its child.
    Real default paths are also timed with their observed family union pinned,
    separately from dominance. progress receives untimed policy/sample events,
    including explicit skipped modes, in the parent, even for a later failure.
    """
    if not isfinite(evolve_timeout) or evolve_timeout <= 0:
        raise ValueError("evolve_timeout must be finite positive seconds")
    cache = (
        reference_cache
        if isinstance(reference_cache, ReferenceCache)
        else ReferenceCache(reference_cache)
    )
    prepared = load_references(inputs, cache)
    rows = []
    for index, (item, ready) in enumerate(zip(inputs, prepared, strict=True)):
        _emit(progress, event="input_start", input=item.name)
        key, oracle_key = ready.physical_sha256, ready.oracle_sha256
        oracle_wall, oracle_cpu = ready.wall_seconds, ready.cpu_seconds
        reference = ready.reference
        _emit(
            progress,
            event="reference_ready",
            input=item.name,
            physical_sha256=oracle_key,
            convergence_error=reference.convergence_error,
        )
        policies = [
            _run_policy(
                item,
                _empty_policy(item, family),
                partial(_measure_policy_observed, item, family, reference, opener),
                evolve_timeout,
                progress,
            )
            for family in (*families, "default")
        ]
        default = policies[-1]
        observed = tuple(
            sorted(
                {
                    name
                    for mode in default.modes
                    for sample in mode.samples
                    for name in sample.paths
                }
            )
        )
        fixed_group = (
            _run_policy(
                item,
                FamilyResult(
                    "fixed_default_group",
                    None,
                    None,
                    [],
                    whitelist=observed,
                    attribution="fixed_family_group",
                ),
                partial(_measure_fixed_observed, item, observed, reference),
                evolve_timeout,
                progress,
            )
            if item.category == "real" and observed
            else None
        )
        rows.append(
            InputResult(
                item.name,
                key,
                oracle_key,
                reference.convergence_error,
                policies,
                dominance(policies),
                timing_equivalents(policies),
                item.category,
                oracle_wall,
                oracle_cpu,
                fixed_group,
            )
        )
        _emit(
            progress,
            event="input_complete",
            input=item.name,
            result=_row_data(rows[-1]),
        )
        print(
            f"{index + 1}/{len(inputs)} {item.name}: "
            f"{sum(p.error is not None for p in policies)} available policies",
            flush=True,
        )
    return rows


def _selected_families(
    names: str | None, *, checking_references: bool
) -> tuple[str, ...]:
    if names is None:
        return ALL_FAMILIES
    if checking_references:
        raise ValueError("--families cannot be combined with --check-references")
    families = tuple(dict.fromkeys(names.split(",")))
    unknown = [name for name in families if name not in ALL_FAMILIES]
    if unknown:
        raise ValueError(
            f"Unknown families: {unknown}. Legal names: {', '.join(ALL_FAMILIES)}"
        )
    return families


def _write_scenario_summary(
    args: argparse.Namespace,
    rows: list[InputResult],
    state: dict[str, str | bool],
    started_at_utc: str,
    manifest_sha256: str,
) -> None:
    # Summary publication is optional for inventory-wide runs.
    from pydantic import TypeAdapter

    from tools.family_pareto_summary import Provenance, build_summary, publish_summary

    provenance = TypeAdapter(Provenance).validate_python(
        {
            **state,
            "started_at_utc": started_at_utc,
            "exclusive": args.exclusive,
        }
    )
    summary = build_summary(
        rows[0],
        manifest_sha256=manifest_sha256,
        measured_families=_selected_families(args.families, checking_references=False),
        provenance=provenance,
    )
    publish_summary(summary, args.summary_output, args.compare_summary)
    print(f"Scenario summary: {args.summary_output}")


def main(argv: list[str] | None = None) -> int:
    """Check all references or measure prepared inputs; failures return nonzero.

    Select frozen inputs with select_inputs. Check all references from the cache
    before timing; a miss fails the batch without solving or writing references.
    --check-references writes reference evidence instead of timing. Measurement
    requires --summary and measures the requested families, default, and its
    fixed observed group. --exclusive is annotation only.
    Comparison failures do not block current summary writes. Preparation or
    measurement failures preserve prior complete reports and journaled samples.
    Write failures may leave partial destination files.
    """
    args = parse_command(argv)
    progress = None
    try:
        families = _selected_families(
            args.families,
            checking_references=args.check_references,
        )
        started_at_utc = datetime.now(timezone.utc).isoformat()
        if args.scenario is None and (
            args.summary_output is not None or args.compare_summary is not None
        ):
            raise ValueError(
                "--summary-output and --compare-summary require --scenario"
            )
        selected = select_inputs(
            args.index, args.scenario, scene_cache=args.scene_cache
        )
        items = [entry.input for entry in selected]
        identities = [entry.identity for entry in selected]
        # Keep the summary field name, but hash record identities, not file paths.
        identity_sha256 = digest(identities)
        run_id = uuid4().hex
        scenario_paths(args, run_id)
        if args.output is None or (not args.check_references and args.summary is None):
            raise ValueError(
                "requires --output and --summary (except reference checking)"
            )
        state = tested_state()
        if args.check_references:
            prepared = load_references(items, ReferenceCache(args.reference_cache))
            args.output.write_text(
                canonical_json(
                    {
                        "records": identities,
                        "tested_state": state,
                        "inputs": [
                            {
                                **identity,
                                "key": entry.key,
                                "convergence_error": entry.reference.convergence_error,
                                "wall_seconds": entry.wall_seconds,
                                "cpu_seconds": entry.cpu_seconds,
                            }
                            for entry, identity in zip(
                                prepared, identities, strict=True
                            )
                        ],
                        "reference_total_wall_seconds": sum(
                            entry.wall_seconds for entry in prepared
                        ),
                        "reference_total_cpu_seconds": sum(
                            entry.cpu_seconds for entry in prepared
                        ),
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            return 0
        if args.partial_output is not None:
            if args.partial_output.resolve() in {
                args.output.resolve(),
                args.summary.resolve(),
            }:
                raise ValueError(
                    "partial output must be separate from complete outputs"
                )
            progress = _new_journal(
                args.partial_output,
                {
                    "event": "run_start",
                    "status": "partial",
                    "run_id": run_id,
                    "records": identities,
                    "tested_state": state,
                },
            )
        rows = run_table(
            items,
            families,
            reference_cache=ReferenceCache(args.reference_cache),
            progress=progress,
            evolve_timeout=args.evolve_timeout,
        )
        result = {
            "schema_version": 1,
            "started_at_utc": started_at_utc,
            "exclusive": args.exclusive,
            "run_id": run_id,
            "measured_families": families,
            "records": identities,
            "tested_state": state,
            "argv": [
                sys.executable,
                "-m",
                "tools.family_pareto",
                *(sys.argv[1:] if argv is None else argv),
            ],
            "libraries": {
                "python": platform.python_version(),
                **{
                    name: version(name)
                    for name in ("zcu-tools", "numpy", "scipy", "numba", "pydantic")
                },
            },
            "native_thread_settings": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMBA_NUM_THREADS",
                )
            },
            "measurement": {
                "entry": "routing.evolve",
                "evolve_timeout_seconds": args.evolve_timeout,
                "telemetry": True,
                "dominance_cpu_source": "process_time around complete routing.evolve",
                "family_cpu_source": "FamilyRouting prepare_cpu_s/apply_cpu_s, calling-thread CPU",
                "budget": 1e-3,
                "workers": 1,
                "maximum_samples_per_mode": 5,
                "slow_first_evolve_wall_seconds": 60,
                "slow_clear_history": "unmeasured; n=0; no median or dominance",
                "slow_retain_history": "same session immediately after first evolve; n=1",
                "reference_cache_only": True,
                "reference_cache": str(args.reference_cache)
                if args.reference_cache
                else None,
                "reference_total_wall_seconds": sum(
                    row.oracle_wall_seconds for row in rows
                ),
                "reference_total_cpu_seconds": sum(
                    row.oracle_cpu_seconds for row in rows
                ),
                "warmups_per_warm_mode": 2,
                "oracle_coarse": [2e-10, 2e-12],
                "oracle_fine": [2e-12, 2e-14],
                "oracle_convergence_limit": 2e-6,
                "accuracy_limit": ACCURACY_LIMIT,
                "dominance": (
                    "both policies' maximum complete-sequence final density errors "
                    f"<= accuracy_limit ({ACCURACY_LIMIT:g}); qualified policies "
                    "are equally accurate; neither policy is default/fixed or "
                    f"directly retained ({', '.join(sorted(DIRECTLY_RETAINED))}); "
                    "per shared measured mode and wall/CPU metric, "
                    "competitor_time < .9 * target_time"
                ),
                "unavailable_exception": "NoValidKernel",
            },
            "inputs": [
                {
                    **_row_data(row),
                    "dominance_same_companions": row.dominance_same_companions,
                }
                for row in rows
            ],
        }
        summary = render_summary(rows, families)
        args.output.write_text(canonical_json(result) + "\n", encoding="utf-8")
        args.summary.write_text(summary, encoding="utf-8")
        print(
            f"Complete matrix: {args.output}; report: {args.summary}; journal: {args.partial_output}"
        )
        if args.scenario is not None:
            _write_scenario_summary(args, rows, state, started_at_utc, identity_sha256)
        _emit(progress, event="run_complete", run_id=run_id)
    except Exception as error:
        try:
            _emit(
                progress,
                event="run_failed",
                error=str(error),
                error_type=type(error).__name__,
            )
        except Exception:
            logging.exception("Could not append partial failure event")
        # CLI isolation preserves failures; only initial domain refusals are unavailable.
        logging.exception("Pareto table failed; no complete report was written")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
