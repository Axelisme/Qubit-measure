"""Public fixed-scenario construction and reproducible manifest freezing."""

import os
from collections.abc import Iterator
from contextlib import ExitStack, closing
from pathlib import Path

import numba
import numpy as np
import pytest
from zcu_tools.program import build_soccfg
from zcu_tools.program.v2 import Pulse, TimelineBuilder
from zcu_tools.program.v2.modules.pulse import PulseCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.simulate.evolution import SecularModel
from zcu_tools.simulators.single_fluxonium.config import parse_single_fluxonium
from zcu_tools.simulators.single_fluxonium.environment import (
    SingleFluxoniumSource,
    single_fluxonium,
)

from tools import family_pareto_scenarios as scene_producer
from tools.family_pareto_inputs import Input, Scene, freeze_records, make_inputs
from tools.family_pareto_scenarios import make_real_inputs
from tools.family_pareto_scene_builders import single_model_input
from tools.family_pareto_settings import BOARD_PROFILE, SINGLE_MODEL

PinnedInventory = tuple[list[Input], dict[str, Path], Path]
NATIVE_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def native_thread_state() -> tuple[dict[str, str | None], int]:
    return (
        {name: os.environ.get(name) for name in NATIVE_THREAD_VARIABLES},
        numba.get_num_threads(),
    )


@pytest.fixture(scope="module", autouse=True)
def native_threads_module_guard() -> Iterator[None]:
    before = native_thread_state()
    yield
    assert native_thread_state() == before, "scenario module leaked native threads"


@pytest.fixture(autouse=True)
def native_threads_guard(
    native_threads_module_guard: None, request: pytest.FixtureRequest
) -> Iterator[None]:
    before = native_thread_state()
    yield
    assert native_thread_state() == before, (
        f"{request.node.nodeid} leaked native thread state"
    )


@pytest.fixture
def restore_native_threads(native_threads_guard: None) -> Iterator[None]:
    environment, mask = native_thread_state()
    try:
        yield
    finally:
        for name, value in environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        numba.set_num_threads(mask)


def test_prepare_checks_pinned_identity_and_keeps_valid_cache(tmp_path: Path) -> None:
    prepare = getattr(scene_producer, "prepare_scenes", None)
    assert callable(prepare), "missing public pinned scene preparer"
    from dataclasses import replace

    from zcu_tools.simulate.evolution import (
        FrozenIndexEntry,
        digest,
        read_frozen_index,
        read_scene_records,
        write_frozen_index,
        write_scene_record,
    )

    declarations = make_inputs()
    (original,) = freeze_records(declarations)
    cache = tmp_path / "scenes"
    index = tmp_path / "synthetic.index.json"
    pinned = write_scene_record(cache, original)
    write_frozen_index(index, (pinned,))
    assert prepare(declarations, {"synthetic": index}, cache) == (pinned,)
    changed = [replace(declarations[0], reason="changed metadata")]
    with pytest.raises(ValueError, match="hash mismatch.*idle_coherence"):
        prepare(changed, {"synthetic": index}, cache)
    assert read_frozen_index(index) == (pinned,)
    assert digest(read_scene_records(cache, (pinned,))[0].metadata) == digest(
        original.metadata
    )
    updated = prepare(changed, {"synthetic": index}, cache, update_index=True)
    assert updated != (pinned,)
    assert read_frozen_index(index) == updated
    assert updated == tuple(
        FrozenIndexEntry.from_record(record) for record in freeze_records(changed)
    )
    # Old pinned numeric data remains usable after an intentional identity update.
    assert digest(read_scene_records(cache, (pinned,))[0].metadata) == digest(
        original.metadata
    )


@pytest.mark.parametrize("change", ["missing", "extra", "renamed", "moved"])
@pytest.mark.parametrize("update_index", [False, True])
def test_prepare_rejects_inventory_drift_before_building(
    tmp_path: Path,
    change: str,
    update_index: bool,
) -> None:
    from dataclasses import replace

    from zcu_tools.simulate.evolution import FrozenIndexEntry, write_frozen_index

    declarations = make_inputs()
    (record,) = freeze_records(declarations)
    index = tmp_path / "synthetic.index.json"
    write_frozen_index(index, (FrozenIndexEntry.from_record(record),))
    built: list[str] = []

    def forbidden_build() -> Scene:
        built.append("built")
        raise AssertionError("inventory mismatch must fail before model work")

    original = replace(declarations[0], build=forbidden_build)
    altered = {
        "missing": [],
        "extra": [original, replace(original, name="extra")],
        "renamed": [replace(original, name="renamed")],
        "moved": [replace(original, category="real")],
    }[change]
    with pytest.raises(ValueError, match="inventory.*(missing|unexpected|category)"):
        scene_producer.prepare_scenes(
            altered, {"synthetic": index}, tmp_path / "cache", update_index=update_index
        )
    assert built == []


@pytest.fixture
def pinned_inventory(tmp_path: Path) -> PinnedInventory:
    from dataclasses import replace

    from zcu_tools.simulate.evolution import FrozenIndexEntry, write_frozen_index

    first = make_inputs()[0]
    declarations = [first, replace(first, name="other", category="real")]
    indexes = {
        category: tmp_path / f"frozen-{category}.index.json"
        for category in ("synthetic", "real")
    }
    for category, path in indexes.items():
        write_frozen_index(
            path,
            (
                FrozenIndexEntry.from_record(record)
                for record in freeze_records(
                    [item for item in declarations if item.category == category]
                )
            ),
        )
    return declarations, indexes, tmp_path / "scenes"


def test_prepare_bulk_rebuilds_only_the_pinned_catalogue(
    pinned_inventory: PinnedInventory,
    monkeypatch: pytest.MonkeyPatch,
    restore_native_threads: None,
) -> None:
    (_, real), indexes, cache = pinned_inventory

    def select_real(scenario: str | None = None) -> list[Input]:
        assert scenario == real.name, "bulk rebuild must select the pinned scenario"
        return [real]

    monkeypatch.setattr(scene_producer, "make_real_inputs", select_real)
    assert (
        scene_producer.main(
            ["--index-dir", str(indexes["real"].parent), "--scene-cache", str(cache)]
        )
        == 0
    )


def test_prepare_single_scenario_updates_only_its_row(
    pinned_inventory: PinnedInventory,
    tmp_path: Path,
    restore_native_threads: None,
) -> None:
    from dataclasses import replace

    from zcu_tools.simulate.evolution import read_frozen_index, read_scene_records

    declarations, indexes, cache = pinned_inventory
    original = {category: read_frozen_index(path) for category, path in indexes.items()}

    def forbidden_build() -> Scene:
        raise AssertionError("single scenario must not build another scene")

    inputs = [
        replace(declarations[0], reason="new reason"),
        replace(declarations[1], build=forbidden_build),
    ]
    assert (
        scene_producer.main(
            [
                "--index-dir",
                str(tmp_path),
                "--scene-cache",
                str(cache),
                "--scenario",
                declarations[0].name,
                "--update-index",
            ],
            inputs=inputs,
        )
        == 0
    )
    updated = read_frozen_index(indexes["synthetic"])
    assert updated != original["synthetic"]
    assert read_frozen_index(indexes["real"]) == original["real"]
    assert read_scene_records(cache, updated)[0].name == declarations[0].name


def test_prepare_publishes_no_indexes_until_all_selected_builders_succeed(
    pinned_inventory: PinnedInventory,
) -> None:
    from dataclasses import replace

    from zcu_tools.simulate.evolution import read_frozen_index

    declarations, indexes, cache = pinned_inventory
    original = {category: read_frozen_index(path) for category, path in indexes.items()}

    def failed_build() -> Scene:
        raise RuntimeError("second builder failed")

    inputs = [
        replace(declarations[0], reason="new reason"),
        replace(declarations[1], build=failed_build),
    ]
    with pytest.raises(RuntimeError, match="second builder failed"):
        scene_producer.prepare_scenes(inputs, indexes, cache, update_index=True)
    assert {
        category: read_frozen_index(path) for category, path in indexes.items()
    } == original


def test_prepare_routes_profile_scenario_without_constructing_other_profiles(
    pinned_inventory: PinnedInventory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restore_native_threads: None,
) -> None:
    from zcu_tools.simulate.evolution import read_frozen_index, read_scene_records

    from tools import dop853_segment

    _, indexes, cache = pinned_inventory
    original = {key: read_frozen_index(path) for key, path in indexes.items()}
    selected_name = "dop853_segment-gaussian-d20-l8-k9-r1-p1"
    constructed: list[dop853_segment.Dop853Coordinates] = []
    factory = dop853_segment.dop853_segment_input

    def observe(coordinates: dop853_segment.Dop853Coordinates) -> Input:
        constructed.append(coordinates)
        return factory(coordinates)

    # Returned scenes cannot expose whether unselected inputs were constructed.
    monkeypatch.setattr(dop853_segment, "dop853_segment_input", observe)
    assert (
        scene_producer.main(
            [
                "--index-dir",
                str(tmp_path),
                "--scene-cache",
                str(cache),
                "--update-index",
                "--scenario",
                selected_name,
            ]
        )
        == 0
    )
    assert constructed == [dop853_segment.Dop853Coordinates()]
    updated = read_frozen_index(indexes["real"])
    assert updated[:-1] == original["real"]
    assert read_frozen_index(indexes["synthetic"]) == original["synthetic"]
    (record,) = read_scene_records(cache, updated[-1:])
    assert record.name == selected_name


@pytest.mark.parametrize("category", ["synthetic", "real"])
def test_prepare_explicit_new_scenario_appends_once_after_caching(
    pinned_inventory: PinnedInventory,
    tmp_path: Path,
    category: str,
    restore_native_threads: None,
) -> None:
    from dataclasses import replace

    from zcu_tools.simulate.evolution import read_frozen_index, read_scene_records

    declarations, indexes, cache = pinned_inventory
    original = {key: read_frozen_index(path) for key, path in indexes.items()}
    new = replace(declarations[0], name="declared-new", category=category)

    def forbidden_build() -> Scene:
        raise AssertionError("append must not build unselected declarations")

    inputs = [replace(item, build=forbidden_build) for item in declarations] + [new]
    argv = [
        "--index-dir",
        str(tmp_path),
        "--scene-cache",
        str(cache),
        "--update-index",
        "--scenario",
        new.name,
    ]
    assert scene_producer.main(argv, inputs=inputs) == 0
    updated = read_frozen_index(indexes[category])
    assert updated[:-1] == original[category]
    assert updated[-1].name == new.name
    assert read_scene_records(cache, updated[-1:])[0].name == new.name
    for other, path in indexes.items():
        if other != category:
            assert read_frozen_index(path) == original[other]
    assert scene_producer.main(argv, inputs=inputs) == 0
    assert read_frozen_index(indexes[category]) == updated


@pytest.mark.parametrize(
    "selection", ["no-update", "unknown", "duplicate", "moved", "category"]
)
def test_prepare_invalid_single_scenario_does_not_build_or_publish(
    pinned_inventory: PinnedInventory, selection: str
) -> None:
    from dataclasses import replace

    from zcu_tools.simulate.evolution import read_frozen_index

    declarations, indexes, cache = pinned_inventory
    original = {key: read_frozen_index(path) for key, path in indexes.items()}
    calls: list[str] = []

    def forbidden_build() -> Scene:
        calls.append("builder")
        raise AssertionError("invalid selection must fail before building")

    new = replace(declarations[0], name="declared-new", build=forbidden_build)
    inputs = [new]
    scenario = new.name
    if selection == "unknown":
        scenario = "not-declared"
    elif selection == "duplicate":
        inputs.append(new)
    elif selection == "moved":
        inputs = [replace(new, name=declarations[1].name)]
        scenario = declarations[1].name
    elif selection == "category":
        inputs = [replace(new, category="not-a-category")]
    with pytest.raises(ValueError, match="inventory.*(missing|ambiguous|category)"):
        scene_producer.prepare_scenes(
            inputs,
            indexes,
            cache,
            scenario=scenario,
            update_index=selection != "no-update",
        )
    assert calls == []
    assert {key: read_frozen_index(path) for key, path in indexes.items()} == original


def test_prepare_failed_new_builder_keeps_indexes_and_existing_numeric_data(
    pinned_inventory: PinnedInventory,
) -> None:
    from dataclasses import replace

    from zcu_tools.simulate.evolution import read_frozen_index, read_scene_records

    declarations, indexes, cache = pinned_inventory
    scene_producer.prepare_scenes(declarations, indexes, cache)
    original = {key: read_frozen_index(path) for key, path in indexes.items()}

    def failed_build() -> Scene:
        raise RuntimeError("new builder failed")

    new = replace(declarations[0], name="declared-new", build=failed_build)
    with pytest.raises(RuntimeError, match="new builder failed"):
        scene_producer.prepare_scenes(
            [*declarations, new], indexes, cache, scenario=new.name, update_index=True
        )
    assert {key: read_frozen_index(path) for key, path in indexes.items()} == original
    for entries in original.values():
        assert [record.name for record in read_scene_records(cache, entries)] == [
            entry.name for entry in entries
        ]


@pytest.fixture(scope="module")
def bias045_model() -> Iterator[SecularModel]:
    settings = parse_single_fluxonium(SINGLE_MODEL)
    settings = settings.model_copy(
        update={
            "dc_bias": settings.dc_bias.model_copy(update={"offset_phi0": 0.45}),
            "drift": None,
        }
    )
    env = single_fluxonium(settings, soccfg=build_soccfg(BOARD_PROFILE))
    with ExitStack() as stack:
        stack.callback(env.close)
        owner = stack.enter_context(
            closing(SingleFluxoniumSource(settings, env.devices))
        )
        facts = owner.model_facts(owner.snapshot())
        stack.enter_context(closing(facts.source))
        assert facts.model.dc_flux == pytest.approx(0.45)
        yield facts.source.model((0,))


def assert_same_model(actual: SecularModel, expected: SecularModel) -> None:
    assert actual.energies_ghz.shape == (21,)
    np.testing.assert_allclose(actual.energies_ghz, expected.energies_ghz)
    np.testing.assert_allclose(actual.rates_per_ns, expected.rates_per_ns)
    np.testing.assert_allclose(actual.dephasing_per_ns, expected.dephasing_per_ns)
    assert len(actual.drives) == len(expected.drives)
    for drive, expected_drive in zip(actual.drives, expected.drives, strict=True):
        assert drive.name == expected_drive.name
        np.testing.assert_allclose(drive.in_phase_ghz, expected_drive.in_phase_ghz)
        np.testing.assert_allclose(drive.quadrature_ghz, expected_drive.quadrature_ghz)


def test_bias045_carrier_scan_uses_biased_model_and_preserves_compiled_offsets(
    bias045_model: SecularModel,
) -> None:
    from tools import family_pareto_scenarios

    item = family_pareto_scenarios.carrier_sweep_bias045_input()
    original = family_pareto_scenarios.carrier_sweep_input()
    with (
        closing((case := item.build()).source),
        closing((base := original.build()).source),
    ):
        model = case.source.model((0,))
        base_model = base.source.model((0,))
        assert_same_model(model, bias045_model)
        assert not np.allclose(model.energies_ghz, base_model.energies_ghz)
        center = model.energies_ghz[1] - model.energies_ghz[0]
        base_center = base_model.energies_ghz[1] - base_model.energies_ghz[0]
        assert len(case.batch.points) == 24
        assert len(case.batch.tracks) == len(base.batch.tracks) == 1
        track, base_track = case.batch.tracks[0], base.batch.tracks[0]
        np.testing.assert_allclose(
            track.frequency_ghz - center,
            base_track.frequency_ghz - base_center,
            atol=1e-8,
        )
        assert np.ptp(track.frequency_ghz) == pytest.approx(
            np.ptp(base_track.frequency_ghz)
        )
        np.testing.assert_array_equal(track.active, base_track.active)
        np.testing.assert_array_equal(track.start_ns, base_track.start_ns)
        np.testing.assert_array_equal(track.duration_ns, base_track.duration_ns)
        np.testing.assert_array_equal(track.amplitude, base_track.amplitude)
        np.testing.assert_array_equal(track.phase_rad, base_track.phase_rad)
        assert all(envelope.kind == "constant" for envelope in track.envelopes)
        np.testing.assert_array_equal(track.envelope_index, base_track.envelope_index)
        np.testing.assert_array_equal(case.batch.end_ns, base.batch.end_ns)
        np.testing.assert_array_equal(case.batch.flux.level, base.batch.flux.level)


def test_bias045_gate_scan_uses_biased_model_and_preserves_compiled_prefixes(
    bias045_model: SecularModel,
) -> None:
    from tools import family_pareto_scenarios

    item = family_pareto_scenarios.gate_sequence_bias045_input()
    original = family_pareto_scenarios.gate_sequence_input()
    with (
        closing((case := item.build()).source),
        closing((base := original.build()).source),
    ):
        model = case.source.model((0,))
        assert_same_model(model, bias045_model)
        assert not np.allclose(model.energies_ghz, base.source.model((0,)).energies_ghz)
        center = model.energies_ghz[1] - model.energies_ghz[0]
        batch = case.batch
        np.testing.assert_array_equal(
            np.sum([track.active for track in batch.tracks], axis=0),
            np.arange(1, 25),
        )
        assert len(batch.tracks) == len(base.batch.tracks)
        for track, base_track in zip(batch.tracks, base.batch.tracks, strict=True):
            np.testing.assert_allclose(
                track.frequency_ghz[track.active], center, atol=1e-8
            )
            np.testing.assert_array_equal(track.active, base_track.active)
            np.testing.assert_array_equal(track.start_ns, base_track.start_ns)
            np.testing.assert_array_equal(track.duration_ns, base_track.duration_ns)
            np.testing.assert_array_equal(track.amplitude, base_track.amplitude)
            np.testing.assert_array_equal(track.phase_rad, base_track.phase_rad)
            assert all(envelope.kind == "constant" for envelope in track.envelopes)
            np.testing.assert_array_equal(
                track.envelope_index, base_track.envelope_index
            )
        for point, count in enumerate(range(1, 25)):
            gates = sorted(
                (track for track in batch.tracks if track.active[point]),
                key=lambda track: track.start_ns[point],
            )
            np.testing.assert_allclose(
                [gate.phase_rad[point] for gate in gates],
                np.resize(np.arange(4) * np.pi / 2, count),
                atol=1e-12,
            )
        np.testing.assert_array_equal(batch.end_ns, base.batch.end_ns)
        np.testing.assert_array_equal(batch.flux.level, base.batch.flux.level)


@pytest.mark.parametrize(
    ("scenario", "original_name"),
    [
        ("random_gate_sequence", "gate_sequence"),
        ("random_shaped_gate_sequence", "shaped_gate_sequence"),
    ],
)
def test_random_gate_scan_preserves_model_pulses_and_companions(
    scenario: str, original_name: str
) -> None:
    (item,) = make_real_inputs(scenario)
    (original,) = make_real_inputs(original_name)
    assert item.companions == original.companions
    with (
        closing((case := item.build()).source),
        closing((reference := original.build()).source),
    ):
        assert_same_model(case.source.model((0,)), reference.source.model((0,)))
        np.testing.assert_array_equal(
            case.source.initial_density, reference.source.initial_density
        )
        assert case.families == reference.families
        batch = case.batch
        assert len(batch.points) == 8
        counts = np.sum([track.active for track in batch.tracks], axis=0)
        assert np.unique(counts).size > 1
        assert counts[0] == 0
        # User-authored seed 4091952314, depth 32: 43 primitives plus one recovery.
        selected_point = 1
        selected = sorted(
            (track for track in batch.tracks if track.active[selected_point]),
            key=lambda track: track.start_ns[selected_point],
        )
        assert len(selected) == 44
        np.testing.assert_allclose(
            [gate.phase_rad[selected_point] for gate in selected[:12]],
            np.deg2rad([90, 90, 0, 90, 0, 90, 0, 90, 0, 270, 0, 90]),
            atol=1e-12,
        )
        assert selected[-1].phase_rad[selected_point] == 0
        exemplar = next(track for track in reference.batch.tracks if track.active[-1])
        # The compiler can add a clock step to support at a different absolute start.
        allowed_durations = np.unique(
            np.concatenate(
                [track.duration_ns[track.active] for track in reference.batch.tracks]
            )
        )
        for point in range(len(batch.points)):
            gates = sorted(
                (track for track in batch.tracks if track.active[point]),
                key=lambda track: track.start_ns[point],
            )
            for gate in gates:
                assert gate.duration_ns[point] in allowed_durations
                for field in ("frequency_ghz", "amplitude"):
                    np.testing.assert_array_equal(
                        getattr(gate, field)[point], getattr(exemplar, field)[-1]
                    )
                actual = gate.envelopes[gate.envelope_index[point]]
                expected = exemplar.envelopes[exemplar.envelope_index[-1]]
                assert actual.kind == expected.kind
                np.testing.assert_array_equal(actual.samples, expected.samples)
            if gates:
                # Readout-start clips generator support rounded on a different clock.
                assert batch.end_ns[point] > gates[-1].start_ns[point]


@pytest.mark.parametrize(
    "scenario", ["random_gate_sequence", "random_shaped_gate_sequence"]
)
def test_random_gate_scan_reproduces_physical_and_oracle_hashes(scenario: str) -> None:
    first = freeze_records(make_real_inputs(scenario))
    second = freeze_records(make_real_inputs(scenario))
    assert [(record.physical_sha256, record.oracle_sha256) for record in first] == [
        (record.physical_sha256, record.oracle_sha256) for record in second
    ]


def test_fixed_scenario_reproduces_hashes_from_fresh_construction() -> None:
    # Full-inventory reconstruction belongs to the storage prepare checklist.
    first = freeze_records(make_real_inputs("carrier_sweep"))
    second = freeze_records(make_real_inputs("carrier_sweep"))
    assert len(first) == len(second) == 1
    assert [(record.physical_sha256, record.oracle_sha256) for record in first] == [
        (record.physical_sha256, record.oracle_sha256) for record in second
    ]


def test_single_model_input_compiles_callback_with_fresh_sources() -> None:
    def emit(builder: TimelineBuilder, center: float) -> None:
        builder.emit(
            Pulse(
                "drive",
                PulseCfg(
                    ch=1,
                    nqz=1,
                    freq=center,
                    gain=0.1,
                    waveform=ConstWaveformCfg(length=0.1),
                ),
            )
        )

    item = single_model_input(
        "custom_single",
        emit,
        {"pulse_sequence": "constant drive, then terminal readout"},
        ("dyson",),
    )
    with (
        closing((first := item.build()).source),
        closing((second := item.build()).source),
    ):
        assert first.source is not second.source
        assert first.name == second.name == "custom_single"
        assert first.families == second.families == ("dyson",)
        assert len(first.batch.points) == 1
        assert len(first.batch.tracks) == 1
        model = first.source.model((0,))
        assert model.energies_ghz.shape == (21,)
        np.testing.assert_allclose(
            first.batch.tracks[0].frequency_ghz,
            model.energies_ghz[1] - model.energies_ghz[0],
        )
        np.testing.assert_allclose(
            first.source.initial_density, second.source.initial_density
        )


def test_gain_scan_compiles_distinct_amplitudes_with_fixed_carrier() -> None:
    from tools import family_pareto_scenarios

    item = family_pareto_scenarios.gain_sweep_input()
    with closing((case := item.build()).source):
        scans = [
            track
            for track in case.batch.tracks
            if np.all(track.active)
            and np.ptp(track.amplitude.real) > 0
            and np.ptp(track.frequency_ghz) == 0
        ]
    assert scans, "a gain scan must compile to distinct amplitudes at fixed carrier"
    assert all(len(track.amplitude) == 24 for track in scans)


def test_length_scan_compiles_monotone_distinct_pulse_supports() -> None:
    from tools.family_pareto_scenarios import length_sweep_input

    durations = []
    for item in [length_sweep_input()]:
        with closing((case := item.build()).source):
            durations.extend(
                track.duration_ns
                for track in case.batch.tracks
                if np.all(track.active) and np.ptp(track.duration_ns) > 0
            )
    assert durations, "a length scan must change compiled pulse support"
    assert all(
        len(values) == 24 and np.all(np.diff(values) > 0) for values in durations
    )


def test_idle_scan_changes_gap_between_fixed_gates() -> None:
    from tools.family_pareto_scenarios import idle_sweep_input

    gaps = []
    for item in [idle_sweep_input()]:
        with closing((case := item.build()).source):
            tracks = case.batch.tracks
            if len(tracks) != 2 or not all(np.all(t.active) for t in tracks):
                continue
            gap = tracks[1].start_ns - tracks[0].start_ns - tracks[0].duration_ns
            if np.ptp(gap) > 0:
                gaps.append(gap)
                assert all(np.ptp(t.duration_ns) == 0 for t in tracks)
    assert gaps, "an idle scan must vary a gap, not the gates' durations"
    assert all(len(gap) == 24 and np.all(np.diff(gap) > 0) for gap in gaps)


def test_gate_scan_preserves_variable_sequence_lengths() -> None:
    from tools.family_pareto_scenarios import gate_sequence_input

    item = gate_sequence_input()
    with closing((case := item.build()).source):
        count = np.sum([track.active for track in case.batch.tracks], axis=0)
        np.testing.assert_array_equal(count, np.arange(1, 25))
        assert np.all(np.diff(case.batch.end_ns) > 0)


def test_long_constant_gate_scan_compiles_original_phase_alphabet() -> None:
    from tools import family_pareto_scenarios

    item = family_pareto_scenarios.long_gate_sequence_input()
    original = family_pareto_scenarios.gate_sequence_input()
    with (
        closing((case := item.build()).source),
        closing((short := original.build()).source),
    ):
        batch = case.batch
        assert len(batch.points) == 3
        np.testing.assert_array_equal(
            np.sum([track.active for track in batch.tracks], axis=0),
            [50, 100, 200],
        )
        np.testing.assert_array_equal(
            case.source.model((0,)).energies_ghz,
            short.source.model((0,)).energies_ghz,
        )
        np.testing.assert_array_equal(
            case.source.initial_density, short.source.initial_density
        )
        prefix = sorted(
            (track for track in short.batch.tracks if track.active[-1]),
            key=lambda track: track.start_ns[-1],
        )
        for point, count in enumerate((50, 100, 200)):
            gates = sorted(
                (track for track in batch.tracks if track.active[point]),
                key=lambda track: track.start_ns[point],
            )
            np.testing.assert_allclose(
                [gate.phase_rad[point] for gate in gates],
                np.resize([0, np.pi / 2, np.pi, 3 * np.pi / 2], count),
                atol=1e-12,
            )
            assert all(
                gate.envelopes[gate.envelope_index[point]].kind == "constant"
                for gate in gates
            )
            np.testing.assert_allclose(
                [gate.duration_ns[point] for gate in gates], 20, atol=2
            )
            for gate, reference in zip(gates[: len(prefix)], prefix, strict=True):
                assert gate.port == reference.port
                for field in (
                    "start_ns",
                    "duration_ns",
                    "frequency_ghz",
                    "phase_rad",
                    "amplitude",
                ):
                    np.testing.assert_array_equal(
                        getattr(gate, field)[point], getattr(reference, field)[-1]
                    )
            gaps = [
                second.start_ns[point]
                - first.start_ns[point]
                - first.duration_ns[point]
                for first, second in zip(gates[:-1], gates[1:], strict=True)
            ]
            assert np.all(np.asarray(gaps) >= 0)
            assert np.any(np.asarray(gaps) > 0)
            assert (
                batch.end_ns[point]
                > gates[-1].start_ns[point] + gates[-1].duration_ns[point]
            )
        assert np.all(np.diff(batch.end_ns) > 0)


def test_shaped_gate_scan_compiles_gaussian_phase_alphabet_prefixes() -> None:
    from tools import family_pareto_scenarios

    item = family_pareto_scenarios.shaped_gate_sequence_input()
    with closing((case := item.build()).source):
        batch = case.batch
        assert len(batch.points) == 24
        for point, count in enumerate(range(1, 25)):
            gates = sorted(
                (track for track in batch.tracks if track.active[point]),
                key=lambda track: track.start_ns[point],
            )
            assert len(gates) == count
            np.testing.assert_allclose(
                [gate.phase_rad[point] for gate in gates],
                np.resize(np.arange(4) * np.pi / 2, count),
                atol=1e-12,
            )
            envelopes = [gate.envelopes[gate.envelope_index[point]] for gate in gates]
            assert all(envelope.kind == "sampled" for envelope in envelopes)
            assert all(np.ptp(envelope.samples.real) > 0 for envelope in envelopes)
        assert np.all(np.diff(batch.end_ns) > 0)


def test_long_shaped_gate_scan_compiles_original_gaussian_alphabet() -> None:
    from tools import family_pareto_scenarios

    item = family_pareto_scenarios.long_shaped_gate_sequence_input()
    original = family_pareto_scenarios.shaped_gate_sequence_input()
    with (
        closing((case := item.build()).source),
        closing((short := original.build()).source),
    ):
        batch = case.batch
        assert len(batch.points) == 3
        np.testing.assert_array_equal(
            np.sum([track.active for track in batch.tracks], axis=0),
            [50, 100, 200],
        )
        np.testing.assert_array_equal(
            case.source.model((0,)).energies_ghz,
            short.source.model((0,)).energies_ghz,
        )
        np.testing.assert_array_equal(
            case.source.initial_density, short.source.initial_density
        )
        prefix = sorted(
            (track for track in short.batch.tracks if track.active[-1]),
            key=lambda track: track.start_ns[-1],
        )
        reference_envelope = prefix[0].envelopes[prefix[0].envelope_index[-1]]
        for point, count in enumerate((50, 100, 200)):
            gates = sorted(
                (track for track in batch.tracks if track.active[point]),
                key=lambda track: track.start_ns[point],
            )
            np.testing.assert_allclose(
                [gate.phase_rad[point] for gate in gates],
                np.resize([0, np.pi / 2, np.pi, 3 * np.pi / 2], count),
                atol=1e-12,
            )
            for gate in gates:
                envelope = gate.envelopes[gate.envelope_index[point]]
                assert envelope.kind == "sampled"
                assert np.ptp(envelope.samples.real) > 0
                np.testing.assert_array_equal(
                    envelope.samples, reference_envelope.samples
                )
                np.testing.assert_array_equal(
                    gate.amplitude[point], prefix[0].amplitude[-1]
                )
                np.testing.assert_array_equal(
                    gate.frequency_ghz[point], prefix[0].frequency_ghz[-1]
                )
            np.testing.assert_allclose(
                [gate.duration_ns[point] for gate in gates], 100, atol=2
            )
            for gate, reference in zip(gates[: len(prefix)], prefix, strict=True):
                assert gate.port == reference.port
                for field in (
                    "start_ns",
                    "duration_ns",
                    "frequency_ghz",
                    "phase_rad",
                    "amplitude",
                ):
                    np.testing.assert_array_equal(
                        getattr(gate, field)[point], getattr(reference, field)[-1]
                    )
            assert all(
                second.start_ns[point]
                >= first.start_ns[point] + first.duration_ns[point]
                for first, second in zip(gates[:-1], gates[1:], strict=True)
            )
            assert (
                batch.end_ns[point]
                > gates[-1].start_ns[point] + gates[-1].duration_ns[point]
            )
        assert np.all(np.diff(batch.end_ns) > 0)


def test_delay_scan_compiles_two_same_qubit_gaussians_from_separated_to_overlapping() -> (
    None
):
    from tools import family_pareto_scenarios

    item = family_pareto_scenarios.overlapping_shaped_tones_input()
    with closing((case := item.build()).source):
        batch = case.batch
        assert len(batch.points) == 24
        assert len(batch.tracks) == 2
        first, second = sorted(batch.tracks, key=lambda track: track.start_ns[0])
        assert np.all(first.active) and np.all(second.active)
        assert first.start_ns[0] + first.duration_ns[0] <= second.start_ns[0]
        assert first.start_ns[-1] == second.start_ns[-1]
        assert first.duration_ns[-1] == second.duration_ns[-1]
        lead = second.start_ns - first.start_ns
        assert np.all(np.diff(lead) < 0)
        assert np.allclose(first.duration_ns, 300, atol=2)
        for track in batch.tracks:
            envelope = track.envelopes[track.envelope_index[0]]
            assert envelope.kind == "sampled" and np.ptp(envelope.samples.real) > 0
        model = case.source.model((0,))
        assert len(model.energies_ghz) == 20
        ports = {drive.name: drive for drive in model.drives}
        assert first.port != second.port
        np.testing.assert_array_equal(
            ports[first.port].in_phase_ghz, ports[second.port].in_phase_ghz
        )


def test_constant_tone_scan_compiles_fully_overlapping_same_qubit_drives() -> None:
    from tools import family_pareto_scenarios

    item = family_pareto_scenarios.overlapping_constant_tones_input()
    with closing((case := item.build()).source):
        batch = case.batch
        assert len(batch.points) == 24
        assert len(batch.tracks) == 2
        first, second = batch.tracks
        assert first.port != second.port
        assert np.all(first.active) and np.all(second.active)
        np.testing.assert_array_equal(first.start_ns, second.start_ns)
        np.testing.assert_array_equal(first.duration_ns, second.duration_ns)
        assert np.all(first.duration_ns > 0)
        for track in batch.tracks:
            assert all(envelope.kind == "constant" for envelope in track.envelopes)
        carrier_ranges = sorted(np.ptp(track.frequency_ghz) for track in batch.tracks)
        assert carrier_ranges[0] == 0 and carrier_ranges[1] > 0
        scanned = max(batch.tracks, key=lambda track: np.ptp(track.frequency_ghz))
        assert np.all(np.diff(scanned.frequency_ghz) > 0)
        model = case.source.model((0,))
        ports = {drive.name: drive for drive in model.drives}
        np.testing.assert_array_equal(
            ports[first.port].in_phase_ghz, ports[second.port].in_phase_ghz
        )
        assert np.any(ports[first.port].in_phase_ghz != 0)
        assert np.all(batch.end_ns >= first.start_ns + first.duration_ns)


def test_joint_scan_compiles_synchronous_independent_drive_ports() -> None:
    from tools.family_pareto_scenarios import simultaneous_drive_input

    synchronous = []
    for item in [simultaneous_drive_input()]:
        with closing((case := item.build()).source):
            tracks = case.batch.tracks
            if len(tracks) != 2 or tracks[0].port == tracks[1].port:
                continue
            first, second = tracks
            assert np.all(first.active) and np.all(second.active)
            np.testing.assert_array_equal(first.start_ns, second.start_ns)
            np.testing.assert_array_equal(first.duration_ns, second.duration_ns)
            assert len(case.batch.points) == 24
            level = tuple(int(value) for value in case.batch.flux.level[0])
            model = case.source.model(level)
            ports = {drive.name: drive for drive in model.drives}
            assert not np.allclose(
                ports[first.port].in_phase_ghz, ports[second.port].in_phase_ghz
            ), "the simultaneous ports must drive independent joint-model operators"
            assert np.all(case.batch.end_ns >= first.start_ns + first.duration_ns)
            synchronous.append(item.name)
    assert synchronous, "a joint scan must preserve two simultaneous physical ports"
