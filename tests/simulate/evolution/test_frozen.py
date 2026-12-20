"""Numeric input persistence at the public evolution boundary."""

import gzip
import json
from contextlib import closing
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from zcu_tools.simulate import evolution, routing
from zcu_tools.simulate.boundary import TimeBase

from tests.simulate.evolution.contract.accuracy_cases import accuracy_case

from ._engine import batch, source, track
from .contract.interaction_reference import interaction_density
from .contract.reference import reference_timeline


def test_coherence_groups_round_trip_with_phase_sensitive_physical_hash(
    tmp_path: Path,
) -> None:
    case = accuracy_case("idle_coherence")
    with closing(case.source):
        model = case.source.model((0,))
        initial = case.source.initial_density
    groups = (((0, 1, 0.1 + 0j), (1, 2, 0.05j)),)
    grouped = replace(model, coherence_groups=groups)
    rephased = replace(model, coherence_groups=(((0, 1, 0.1 + 0j), (1, 2, -0.05j)),))
    path = tmp_path / "grouped-input.json"
    with (
        closing(evolution.ModelSource(initial, lambda level: grouped)) as source,
        closing(evolution.ModelSource(initial, lambda level: rephased)) as other,
    ):
        physical = evolution.physical_input(source, case.batch)
        record = evolution.FrozenRecord("grouped", physical)
        other_record = replace(
            record, physical=evolution.physical_input(other, case.batch)
        )
        assert record.physical_sha256 != other_record.physical_sha256
        assert record.oracle_sha256 != other_record.oracle_sha256
        evolution.write_frozen_input(path, source, case.batch)
    manifest = tmp_path / "grouped-inputs.json.gz"
    evolution.write_frozen_manifest(manifest, (record,))
    (restored_record,) = evolution.read_frozen_manifest(manifest)
    for decode in (
        lambda: evolution.read_physical_input(physical),
        lambda: evolution.read_frozen_input(path),
        lambda: evolution.read_physical_input(restored_record.physical),
    ):
        with closing(decode().source) as restored:
            assert restored.model((0,)).coherence_groups == groups
            assert restored.model((0,)).content_identity == grouped.content_identity


def test_no_group_model_keeps_base_content_identity_pin_and_reference_key() -> None:
    # Preserve the no-group cache namespace across physical container upgrades.
    case = accuracy_case("idle_coherence")
    with closing(case.source):
        assert case.source.model((0,)).content_identity == "synthetic-3"
        record = evolution.FrozenRecord(
            case.name, evolution.physical_input(case.source, case.batch)
        )
        assert (
            record.physical_sha256
            == "3a3fbbdd517f58edc8bad8519d14440cb70a33a82f571adbfafda50991e2f267"
        )
        assert (
            evolution.reference_key(case.source, case.batch)
            == "c49b3f512016cb83d3b1f2bc2f89192753772da5a83e6e4c4da4109c4d4a62ee"
        )


def test_frozen_input_rejects_out_of_range_phase_reference() -> None:
    drive = track(1, evolution.EnvelopeSpec("constant"))
    timeline = replace(batch(1), tracks=(drive,))
    with closing(source()) as src:
        physical = json.loads(
            evolution.canonical_json(evolution.physical_input(src, timeline))
        )
    physical["batch"]["tracks"][0]["phase_reference_ns"] = [10**400, 1]
    with pytest.raises(ValueError, match="phase_reference_ns"):
        evolution.read_physical_input(physical)


def test_frozen_round_trip_replays_a_nonzero_rational_phase_reference(tmp_path: Path):
    reference = Fraction(-17, 13)
    envelope = evolution.EnvelopeSpec(
        "sampled", np.array([0.2, 0.9]), np.array([0.0, 3.0])
    )
    original = replace(
        track(1, envelope),
        phase_rad=np.array([0.75]),
        phase_reference_ns=reference,
    )
    timeline = replace(batch(1), tracks=(original,))
    # Calculate a zero-reference equivalent independently from frequency and clock.
    equivalent = replace(
        timeline,
        tracks=(
            replace(
                original,
                phase_reference_ns=Fraction(0),
                phase_rad=np.array([0.75 + 2 * np.pi * 0.1 * 17 / 13]),
            ),
        ),
    )
    standalone, manifest = tmp_path / "input.json", tmp_path / "manifest.json.gz"
    with closing(source()) as src:
        evolution.write_frozen_input(standalone, src, timeline)
        record = evolution.FrozenRecord(
            "replay", evolution.physical_input(src, timeline)
        )
        evolution.write_frozen_manifest(manifest, (record,))
        # Two exact references that round to the same float must not share a key.
        nearby = replace(
            timeline,
            tracks=(
                replace(original, phase_reference_ns=reference + Fraction(1, 10**22)),
            ),
        )
        assert evolution.reference_key(src, timeline) != evolution.reference_key(
            src, nearby
        )
    restored = evolution.read_frozen_input(standalone)
    with closing(restored.source):
        assert restored.batch.tracks[0].phase_reference_ns == reference
        assert_array_equal(restored.batch.tracks[0].phase_rad, [0.75])

    (restored_record,) = evolution.read_frozen_manifest(manifest)
    replay = evolution.read_physical_input(restored_record.physical)
    with closing(replay.source), closing(evolution.Engine(1, backend="cpu")) as engine:
        expected = routing.evolve(
            engine, replay.source, (equivalent,), families=("dop853",), budget=1e-8
        )
        actual = routing.evolve(
            engine, replay.source, (replay.batch,), families=("dop853",), budget=1e-8
        )
        assert (
            actual.paths.segments_by_kernel
            == expected.paths.segments_by_kernel
            == {"dop853": 1}
        )
        lab = reference_timeline(replay.source, replay.batch, rtol=2e-12, atol=2e-14)
        interaction = interaction_density(
            replay.source, replay.batch, evolution.SolverTolerances(2e-12, 2e-14)
        )
    assert replay.batch.tracks[0].phase_reference_ns == reference
    np.testing.assert_allclose(actual.densities, expected.densities, rtol=0, atol=1e-9)
    np.testing.assert_allclose(lab, expected.densities, rtol=0, atol=1e-8)
    np.testing.assert_allclose(interaction, expected.densities, rtol=0, atol=1e-8)


def test_exact_folded_phase_survives_another_tracks_boundary_and_frozen_replay(
    tmp_path: Path,
) -> None:
    clock = TimeBase(Fraction(3000))
    envelope = evolution.EnvelopeSpec(
        "sampled", np.array([0.3, 0.7]), np.array([0.0, 13.0])
    )
    seed = track(1, envelope)
    densities = []
    with (
        closing(source()) as src,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        for origin in (0, 3 * 2**41):
            first = replace(
                _clocked_track(seed, clock, origin, 1, 64),
                amplitude=np.array([0.1]),
            )
            second = replace(first, amplitude=np.array([-0.07]))
            splitter = replace(
                _clocked_track(seed, clock, origin, 35, 30),
                amplitude=np.array([0.04]),
            )
            timeline = replace(
                batch(1),
                tracks=(first, second, splitter),
                start_ns=first.start_ns,
                end_ns=clock.ns(np.array([origin + 65])),
                initial_densities=src.initial_density[None],
            )
            result = routing.evolve(
                engine, src, (timeline,), families=("dop853",), budget=1e-8
            )
            assert result.paths.segments_by_kernel == {"dop853": 2}
            densities.append(result.densities)
        path = tmp_path / "exact.json"
        evolution.write_frozen_input(path, src, timeline)
        restored = evolution.read_frozen_input(path)
        with closing(restored.source):
            selected = restored.batch.select_points([0])
            assert evolution.reference_key(
                restored.source, selected
            ) == evolution.reference_key(src, timeline)
            float_only = replace(
                timeline,
                tracks=tuple(replace(t, exact_timing=None) for t in timeline.tracks),
            )
            assert evolution.reference_key(src, timeline) != evolution.reference_key(
                src, float_only
            )
            with pytest.raises(ValueError, match="exact event timing"):
                reference_timeline(restored.source, selected)
            with pytest.raises(ValueError, match="exact event timing"):
                interaction_density(
                    restored.source, selected, evolution.SolverTolerances(2e-12, 2e-14)
                )
            replay = routing.evolve(
                engine, restored.source, (selected,), families=("dop853",), budget=1e-8
            )
            np.testing.assert_array_equal(replay.densities, densities[-1])
    np.testing.assert_allclose(*densities, rtol=0, atol=1e-9)


def _clocked_track(
    seed: evolution.DriveTrack, clock: TimeBase, origin: int, onset: int, duration: int
) -> evolution.DriveTrack:
    starts = np.array([origin + onset], dtype=np.int64)
    lengths = np.array([duration], dtype=np.int64)
    return replace(
        seed,
        start_ns=clock.ns(starts),
        duration_ns=clock.ns(lengths),
        phase_reference_ns=clock.exact_ns(origin),
        exact_timing=evolution.DriveTiming(clock, starts, lengths, (39,)),
    )


@pytest.mark.parametrize("container", ["input", "manifest"])
@pytest.mark.parametrize("version", [2, 3])
def test_previous_physical_containers_are_rejected_with_valid_hashes(
    tmp_path: Path, container: str, version: int
) -> None:
    case = accuracy_case("idle_coherence")
    with closing(case.source):
        physical = evolution.physical_input(case.source, case.batch)
    physical["models"] = [
        {key: value for key, value in model.items() if key != "coherence_groups"}
        for model in json.loads(evolution.canonical_json(physical))["models"]
    ]
    standalone, manifest = _signed_frozen_files(
        tmp_path, evolution.FrozenRecord(case.name, physical), version=version
    )
    decode = {
        "input": lambda: evolution.read_frozen_input(standalone).source.close(),
        "manifest": lambda: evolution.read_frozen_manifest(manifest),
    }
    with pytest.raises(ValueError, match=f"unsupported frozen {container} version"):
        decode[container]()


def test_manifest_round_trip_is_deterministic_and_rejects_invalid_identity(
    tmp_path: Path,
) -> None:
    assert callable(getattr(evolution, "write_frozen_manifest", None)), (
        "missing public frozen manifest codec"
    )
    case = accuracy_case("idle_coherence")
    with closing(case.source):
        physical = evolution.physical_input(case.source, case.batch)
        oracle_hash = evolution.digest(
            evolution.physical_input(case.source, case.batch, include_identity=False)
        )
    metadata = {"opaque": [None, True, 3, "caller-owned"], "category": "arbitrary"}
    records = (
        evolution.FrozenRecord("second", physical, metadata),
        evolution.FrozenRecord("first", physical),
    )
    path, other = tmp_path / "inputs.gz", tmp_path / "different-name.gz"
    evolution.write_frozen_manifest(path, records)
    evolution.write_frozen_manifest(other, records)
    assert path.read_bytes() == other.read_bytes()
    restored = evolution.read_frozen_manifest(path)
    assert tuple(record.name for record in restored) == ("second", "first")
    assert restored[0].metadata == metadata
    assert restored[1].metadata is None
    assert evolution.canonical_json(restored[0].physical) == evolution.canonical_json(
        physical
    )
    assert restored[0].physical_sha256 == evolution.digest(physical)
    assert restored[0].oracle_sha256 == oracle_hash
    with pytest.raises(ValueError, match="duplicate"):
        evolution.write_frozen_manifest(other, (records[0], records[0]))
    original = gzip.decompress(path.read_bytes())
    for field in ("physical_sha256", "oracle_sha256"):
        payload = json.loads(original)
        payload["inputs"][0][field] = "0" * 64
        other.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
        with pytest.raises(ValueError, match="hash"):
            evolution.read_frozen_manifest(other)
    payload = json.loads(original)
    payload["inputs"].append(payload["inputs"][0])
    other.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
    with pytest.raises(ValueError, match="duplicate"):
        evolution.read_frozen_manifest(other)


def test_index_cache_round_trip_preserves_order_and_metadata(tmp_path: Path) -> None:
    write_record = getattr(evolution, "write_scene_record", None)
    assert callable(write_record), "missing public single-record scene cache writer"
    case = accuracy_case("idle_coherence")
    with closing(case.source):
        physical = evolution.physical_input(case.source, case.batch)
    records = (
        evolution.FrozenRecord("second", physical, {"opaque": 2}),
        evolution.FrozenRecord("first", physical, None),
    )
    cache, index = tmp_path / "cache", tmp_path / "index.json"
    entries = tuple(evolution.write_scene_record(cache, record) for record in records)
    evolution.write_frozen_index(index, entries)
    restored = evolution.read_scene_records(cache, evolution.read_frozen_index(index))
    assert [record.name for record in restored] == ["second", "first"]
    assert [record.metadata for record in restored] == [{"opaque": 2}, None]
    assert [record.physical_sha256 for record in restored] == [
        record.physical_sha256 for record in records
    ]
    assert entries[0].metadata_sha256 == evolution.digest({"opaque": 2})


def test_scene_index_rejects_version_missing_and_mismatched_records(
    tmp_path: Path,
) -> None:
    case = accuracy_case("idle_coherence")
    with closing(case.source):
        record = evolution.FrozenRecord(
            "pinned",
            evolution.physical_input(case.source, case.batch),
            {"opaque": True},
        )
    entry = evolution.FrozenIndexEntry.from_record(record)
    cache, index = tmp_path / "cache", tmp_path / "index.json"
    evolution.write_frozen_index(index, (entry,))
    payload = json.loads(index.read_text())
    index.write_text(json.dumps({"version": 1, "inputs": payload["inputs"]}))
    with pytest.raises(ValueError, match="version"):
        evolution.read_frozen_index(index)
    with pytest.raises(FileNotFoundError, match=f"pinned.*{entry.physical_sha256}"):
        evolution.read_scene_records(cache, (entry,))
    evolution.write_scene_record(cache, record)
    wrong = replace(entry, oracle_sha256="0" * 64)
    with pytest.raises(ValueError, match="hash/name mismatch.*pinned"):
        evolution.read_scene_records(cache, (wrong,))
    # The filename identity cannot hide a modified opaque metadata payload.
    evolution.write_frozen_manifest(
        entry.cache_path(cache), (replace(record, metadata={"opaque": False}),)
    )
    with pytest.raises(ValueError, match="hash/name mismatch.*pinned"):
        evolution.read_scene_records(cache, (entry,))
    evolution.write_frozen_manifest(
        entry.cache_path(cache), (record, replace(record, name="extra"))
    )
    with pytest.raises(ValueError, match="hash/name mismatch.*pinned"):
        evolution.read_scene_records(cache, (entry,))


def test_atomic_scene_publication_preserves_pins_on_replace_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    case = accuracy_case("idle_coherence")
    with closing(case.source):
        record = evolution.FrozenRecord(
            "pinned", evolution.physical_input(case.source, case.batch)
        )
    entry = evolution.write_scene_record(tmp_path / "cache", record)
    index = tmp_path / "index.json"
    evolution.write_frozen_index(index, (entry,))
    changed = replace(entry, metadata_sha256="0" * 64)

    def fail_replace(source: object, destination: object) -> None:
        # Atomic replace is the filesystem boundary, not codec internals.
        assert evolution.read_frozen_index(index) == (entry,)
        raise OSError("injected publication failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="publication failure"):
        evolution.write_frozen_index(index, (changed,))
    assert evolution.read_frozen_index(index) == (entry,)
    with pytest.raises(OSError, match="publication failure"):
        evolution.write_scene_record(
            tmp_path / "cache", replace(record, metadata="new")
        )
    assert (
        evolution.read_scene_records(tmp_path / "cache", (entry,))[0].name == "pinned"
    )
    with pytest.raises(FileNotFoundError):
        evolution.read_scene_records(
            tmp_path / "cache",
            (evolution.FrozenIndexEntry.from_record(replace(record, metadata="new")),),
        )


@pytest.mark.parametrize("loops", [1, 2])
def test_zero_point_round_trip_preserves_empty_array_dtypes_and_loop_shape(
    tmp_path: Path, loops: int
) -> None:
    case = accuracy_case("idle_coherence")
    batch = evolution.TimelineBatch(
        np.empty(0, dtype=np.int64),
        (),
        evolution.FluxSchedule(
            np.array([0], dtype=np.int64),
            np.empty(0),
            np.empty((0, loops), dtype=np.int64),
        ),
        np.empty(0),
    )
    with closing(case.source):
        path = tmp_path / "empty.json"
        evolution.write_frozen_input(path, case.source, batch)
        restored = evolution.read_frozen_input(path)
        with closing(restored.source):
            assert_array_equal(restored.batch.points, batch.points)
            assert restored.batch.points.dtype == np.int64
            assert_array_equal(restored.batch.flux.offsets, batch.flux.offsets)
            assert restored.batch.flux.offsets.dtype == np.int64
            assert_array_equal(restored.batch.flux.start_ns, batch.flux.start_ns)
            assert restored.batch.flux.start_ns.dtype == np.float64
            assert restored.batch.flux.level.shape == (0, loops)
            assert restored.batch.flux.level.dtype == np.int64
            assert_array_equal(restored.batch.end_ns, batch.end_ns)
            assert restored.batch.end_ns.dtype == np.float64
            assert evolution.canonical_json(
                evolution.physical_input(restored.source, restored.batch)
            ) == evolution.canonical_json(evolution.physical_input(case.source, batch))


def _empty_numeric_input(loops: int, size: int = 2) -> evolution.FrozenInput:
    model = evolution.SecularModel(
        (0,) * loops,
        "empty-numeric-model",
        np.arange(size, dtype=np.float64),
        np.eye(size, dtype=np.complex128),
        (),
        np.zeros((size, size)),
        np.zeros((size, size)),
    )
    source = evolution.ModelSource(
        np.eye(size, dtype=np.complex128) / size,
        lambda level: model,
        evolution.FluxExpansion(np.diag(model.energies_ghz).astype(complex), ()),
    )
    batch = evolution.TimelineBatch(
        np.empty(0, dtype=np.int64),
        (),
        evolution.FluxSchedule(
            np.array([0], dtype=np.int64),
            np.empty(0),
            np.empty((0, loops), dtype=np.int64),
        ),
        np.empty(0),
    )
    return evolution.FrozenInput(source, batch)


@pytest.mark.parametrize(
    "field",
    [[], None, [[[1, 0]]], [[[0, {"real": True, "imag": 0}], [0, 0]]]],
    ids=["empty", "null", "wrong-shape", "nonnumeric"],
)
def test_explicit_invalid_collapse_is_rejected_even_with_correct_hashes(
    tmp_path: Path,
    field: object,
) -> None:
    fixture = _empty_numeric_input(1)
    with closing(fixture.source):
        physical = json.loads(
            evolution.canonical_json(
                evolution.physical_input(fixture.source, fixture.batch)
            )
        )
    physical["models"][0]["collapse_operators"] = field
    record = evolution.FrozenRecord("invalid-loss", physical)
    manifest = tmp_path / "scenes.json.gz"
    with pytest.raises(ValueError, match="collapse_operators"):
        evolution.write_frozen_manifest(manifest, (record,))
    assert not manifest.exists()

    standalone, manifest = _signed_frozen_files(tmp_path, record)
    for decode in (
        lambda: evolution.read_physical_input(physical),
        lambda: evolution.read_frozen_input(standalone),
        lambda: evolution.read_frozen_manifest(manifest),
    ):
        with pytest.raises(ValueError, match="collapse_operators"):
            decode()


def _signed_frozen_files(
    directory: Path,
    record: evolution.FrozenRecord,
    *,
    version: int = evolution.FROZEN_PHYSICAL_VERSION,
) -> tuple[Path, Path]:
    # An external producer can supply matching digests for malformed physics.
    payload = {
        "version": version,
        "physical": record.physical,
        "physical_sha256": record.physical_sha256,
    }
    standalone = directory / "input.json"
    standalone.write_text(evolution.canonical_json(payload), encoding="utf-8")
    manifest = directory / "scenes.json.gz"
    manifest.write_bytes(
        gzip.compress(
            evolution.canonical_json(
                {
                    "version": version,
                    "inputs": [
                        {
                            **payload,
                            "name": record.name,
                            "metadata": record.metadata,
                            "oracle_sha256": record.oracle_sha256,
                        }
                    ],
                }
            ).encode()
        )
    )
    return standalone, manifest


@pytest.mark.parametrize("codec", ["physical", "standalone", "manifest", "write"])
def test_frozen_codec_rejects_duplicate_flux_level_with_correct_hashes(
    tmp_path: Path, codec: str
) -> None:
    fixture = _empty_numeric_input(1)
    with closing(fixture.source):
        physical = json.loads(
            evolution.canonical_json(
                evolution.physical_input(fixture.source, fixture.batch)
            )
        )
    [secular] = physical["models"]
    explicit = {
        **secular,
        "collapse_operators": [[[0, {"real": 0, "imag": 0.2}], [0, 0]]],
    }
    physical["models"] = [explicit, secular]
    record = evolution.FrozenRecord("duplicate-level", physical)
    standalone, manifest = _signed_frozen_files(tmp_path, record)
    if codec == "write":
        output = tmp_path / "output.json.gz"
        with pytest.raises(ValueError, match="duplicate frozen flux level"):
            evolution.write_frozen_manifest(output, (record,))
        assert not output.exists()
        return

    decode = {
        "physical": lambda: evolution.read_physical_input(physical).source.close(),
        "standalone": lambda: evolution.read_frozen_input(standalone).source.close(),
        "manifest": lambda: evolution.read_frozen_manifest(manifest),
    }
    with pytest.raises(ValueError, match="duplicate frozen flux level"):
        decode[codec]()


@pytest.mark.parametrize("loops", [1, 2])
def test_zero_point_waveform_round_trip_preserves_loop_shape(
    tmp_path: Path, loops: int
) -> None:
    original = _empty_numeric_input(loops)
    with closing(original.source):
        batch = replace(
            original.batch,
            flux_waveform=evolution.FluxWaveform(
                np.array([0], dtype=np.int64), np.empty(0), np.empty((0, loops))
            ),
        )
        path = tmp_path / "empty-waveform.json"
        evolution.write_frozen_input(path, original.source, batch)
        restored = evolution.read_frozen_input(path)
        with closing(restored.source):
            waveform = restored.batch.flux_waveform
            assert waveform is not None
            assert waveform.flux.shape == (0, loops)
            assert waveform.flux.dtype == np.float64
            assert_array_equal(waveform.offsets, [0])
            assert waveform.offsets.dtype == np.int64
            assert waveform.time_ns.shape == (0,)
            assert waveform.time_ns.dtype == np.float64
            assert restored.batch.start_ns is None
            assert restored.batch.initial_densities is None
            assert evolution.canonical_json(
                evolution.physical_input(restored.source, restored.batch)
            ) == evolution.canonical_json(
                evolution.physical_input(original.source, batch)
            )


@pytest.mark.parametrize(("loops", "size"), [(1, 2), (2, 3)])
@pytest.mark.parametrize("with_waveform", [False, True])
def test_zero_point_continuation_round_trip_preserves_density_shape(
    tmp_path: Path, loops: int, size: int, *, with_waveform: bool
) -> None:
    original = _empty_numeric_input(loops, size)
    with closing(original.source):
        batch = replace(
            original.batch,
            start_ns=np.empty(0),
            initial_densities=np.empty((0, size, size), dtype=np.complex128),
            flux_waveform=evolution.FluxWaveform(
                np.array([0], dtype=np.int64), np.empty(0), np.empty((0, loops))
            )
            if with_waveform
            else None,
        )
        path = tmp_path / "empty-continuation.json"
        evolution.write_frozen_input(path, original.source, batch)
        restored = evolution.read_frozen_input(path)
        with closing(restored.source):
            starts = restored.batch.start_ns
            densities = restored.batch.initial_densities
            assert starts is not None
            assert starts.shape == (0,)
            assert starts.dtype == np.float64
            assert densities is not None
            assert densities.shape == (0, size, size)
            assert densities.dtype == np.complex128
            assert_array_equal(
                restored.source.initial_density, original.source.initial_density
            )
            if with_waveform:
                waveform = restored.batch.flux_waveform
                assert waveform is not None
                assert waveform.flux.shape == (0, loops)
                assert waveform.flux.dtype == np.float64
            else:
                assert restored.batch.flux_waveform is None
            assert evolution.canonical_json(
                evolution.physical_input(restored.source, restored.batch)
            ) == evolution.canonical_json(
                evolution.physical_input(original.source, batch)
            )


def test_numeric_round_trip_preserves_models_tracks_flux_and_point_order(
    tmp_path: Path,
) -> None:
    write = getattr(evolution, "write_frozen_input", None)
    read = getattr(evolution, "read_frozen_input", None)
    assert callable(write), "missing public numeric input writer"
    assert callable(read), "missing public numeric input reader"
    case = accuracy_case("continuous_flux")
    batch = replace(case.batch, points=np.array([17, 3]))
    with closing(case.source):
        path = tmp_path / "input.json"
        evolution.write_frozen_input(path, case.source, batch)
        restored = evolution.read_frozen_input(path)
        with closing(restored.source):
            assert_array_equal(restored.batch.points, [17, 3])
            assert restored.batch.points.dtype == np.int64
            assert_array_equal(
                restored.source.initial_density, case.source.initial_density
            )
            assert restored.source.initial_density.dtype == np.complex128
            assert_array_equal(restored.batch.flux.level, batch.flux.level)
            assert restored.batch.flux.level.dtype == np.int64
            assert_array_equal(restored.batch.end_ns, batch.end_ns)
            assert restored.batch.end_ns.dtype == np.float64
            assert_array_equal(restored.batch.tracks[0].active, batch.tracks[0].active)
            assert restored.batch.tracks[0].active.dtype == np.bool_
            assert_array_equal(
                restored.batch.tracks[0].envelopes[0].samples,
                batch.tracks[0].envelopes[0].samples,
            )
            assert_array_equal(
                restored.source.model((0,)).drives[0].in_phase_ghz,
                case.source.model((0,)).drives[0].in_phase_ghz,
            )
            assert_array_equal(
                restored.source.flux_expansion().static,
                case.source.flux_expansion().static,
            )
            assert (
                restored.source.slow_envelope_segments_per_period
                == case.source.slow_envelope_segments_per_period
            )
            assert restored.batch.flux_waveform is not None
            assert batch.flux_waveform is not None
            assert_array_equal(
                restored.batch.flux_waveform.flux, batch.flux_waveform.flux
            )
            assert evolution.canonical_json(
                evolution.physical_input(restored.source, restored.batch)
            ) == evolution.canonical_json(evolution.physical_input(case.source, batch))
