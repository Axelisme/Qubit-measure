"""Shared accepted-writeback executor over a bound point and opaque parameter metadata."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from zcu_tools.cfg_model import ArbWaveformCfg, ConstWaveformCfg, PulseSpec
from zcu_tools.core.waveform_format import validate_samples
from zcu_tools.resources.entry import (
    AcceptedPayload,
    AnalyzedPayload,
    ParameterView,
    ResultEntry,
    capture_storage,
    document_value,
    snapshot,
    source_path,
)
from zcu_tools.resources.entry.storage import bind_record_table
from zcu_tools.resources.entry.writeback import (
    ArbAssetWriteback,
    BoundDocumentWritebackTarget,
    ModuleWriteback,
    ParameterUpdate,
    ParameterWriteback,
    RecordWriteback,
    WaveformWriteback,
    WritebackApplyError,
    WritebackEvidence,
    apply_writeback,
    commit_parameter_updates,
)
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase, ArbWaveformError


@pytest.fixture
def point(tmp_path: Path) -> ParameterView:
    entry = ResultEntry.create(
        "entry", result_root=tmp_path / "results", database_root=tmp_path / "db"
    )
    entry.parameters().add_component(
        "Q1", kind="fake/drive/a", rate=5000.0, duration=10.0
    )
    point = entry.new_point("a")
    with point.edit() as draft:
        draft.set_meta("Q1.duration", {"stderr": 0.5, "comment": "kept"})
        draft.set_meta("Q1.rate", {"stderr": 9.0, "source": "old run"})
    return point


def test_add_component_in_edit_view_commits_registered_defaults(
    point: ParameterView,
) -> None:
    with point.edit() as draft:
        draft.add_component("Q2", kind="fake/drive/a", rate=6123.4)
        with pytest.raises(ValueError, match="already exists"):
            draft.add_component("Q2", kind="fake/drive/a", rate=1.0)
        with pytest.raises(ValueError, match="missing-kind"):
            draft.add_component("Q3", kind="missing-kind", rate=1.0)
        draft.set("Q2.duration", 12.0)
    assert point.Q2.rate == 6123.4
    assert point.Q2.duration == 12.0
    assert document_value(snapshot(point), "Q2.ext") == {}


@pytest.mark.parametrize("scope", ["point", "global"])
@pytest.mark.parametrize(
    "failure", [None, "no-create", "invalid-kind", "invalid-value"]
)
def test_parameter_batch_upserts_only_when_requested_and_commits_atomically(
    entry: ResultEntry, scope: str, failure: str | None
) -> None:
    entry.parameters().add_component(
        "Q1", kind="fake/drive/a", rate=5000.0, duration=10.0
    )
    point = entry.new_point("upsert")
    view = point if scope == "point" else entry.parameters()
    before = source_path(view).read_bytes()
    updates = (
        ParameterUpdate("Q1.rate", 6012.3, create_kind="unused-kind-for-existing"),
        ParameterUpdate(
            "Q2.rate",
            6123.4,
            {"note": "new"},
            create_kind=None if failure == "no-create" else "fake/drive/a",
        ),
    )
    if failure == "invalid-kind":
        updates += (ParameterUpdate("Q3.rate", 1.0, create_kind="missing-kind"),)
    elif failure == "invalid-value":
        updates += (ParameterUpdate("Q1.duration", "invalid"),)
    if failure is not None:
        with pytest.raises((AttributeError, ValueError)):
            commit_parameter_updates(view, updates)
        assert source_path(view).read_bytes() == before
        assert tuple(snapshot(view).components) == ("Q1",)
    else:
        assert commit_parameter_updates(view, updates) == (6012.3, 6123.4)
        assert document_value(snapshot(view), "Q1.duration") == 10.0
        assert document_value(snapshot(view), "Q2.kind") == "fake/drive/a"
        assert document_value(snapshot(view), "Q2.rate") == 6123.4
        assert snapshot(view).components["Q2"].model_dump()["duration"] is None
        assert document_value(snapshot(view), "Q2.ext") == {}
        assert view.meta("Q2.rate") == {"note": "new"}
        assert tuple(
            snapshot(entry.parameters() if scope == "point" else point).components
        ) == ("Q1",)


@pytest.mark.parametrize("scope", [None, "P1"])
def test_parameter_updates_write_only_the_bound_scope(
    entry: ResultEntry, scope: str | None
) -> None:
    global_view = entry.parameters()
    global_view.add_component("Q1", kind="fake/drive/a", rate=5000.0)
    point_view = entry.new_point("P1")
    assert type(global_view) is type(point_view) is ParameterView
    views = {None: global_view, "P1": point_view}
    other = views["P1" if scope is None else None]
    other_bytes = source_path(other).read_bytes()

    assert commit_parameter_updates(
        views[scope], (ParameterUpdate("Q1.rate", 6100.0),)
    ) == (6100.0,)

    assert source_path(other).read_bytes() == other_bytes
    reopened = ResultEntry.open(
        entry.result_path.name,
        result_root=entry.result_path.parent,
        database_root=entry.database_path.parent,
    )
    assert reopened.parameters(scope).Q1.rate == 6100.0
    assert reopened.parameters("P1" if scope is None else None).Q1.rate == 5000.0


def target(point: ParameterView) -> BoundDocumentWritebackTarget:
    return BoundDocumentWritebackTarget(point, capture_storage(point))


@pytest.mark.parametrize("scope", [None, "P1"])
@pytest.mark.parametrize(
    "mismatch", ["entry", "result-root", "database-root", "scope", "point"]
)
def test_writeback_target_rejects_storage_from_another_location(
    entry: ResultEntry, tmp_path: Path, scope: str | None, mismatch: str
) -> None:
    entry.new_point("P1")
    view = entry.parameters(scope)
    other_name = "other" if mismatch == "entry" else "entry"
    other_results = (
        tmp_path / "other-results"
        if mismatch == "result-root"
        else entry.result_path.parent
    )
    other_database = (
        tmp_path / "other-database"
        if mismatch == "database-root"
        else entry.database_path.parent
    )
    if mismatch in ("database-root", "scope", "point"):
        other = ResultEntry.open(
            other_name, result_root=other_results, database_root=other_database
        )
    else:
        other = ResultEntry.create(
            other_name, result_root=other_results, database_root=other_database
        )
        other.new_point("P1")
    other_scope = ("P1" if scope is None else None) if mismatch == "scope" else scope
    if mismatch == "point":
        other.new_point("P2")
        other_scope = "P2"
    storage = capture_storage(other.parameters(other_scope))
    before = source_path(view).read_bytes()

    with pytest.raises(ValueError, match="same bound document"):
        BoundDocumentWritebackTarget(view, storage)

    assert source_path(view).read_bytes() == before
    assert entry.ledger.events() == other.ledger.events() == ()


def evidence() -> WritebackEvidence:
    return WritebackEvidence(origin="notebook", run_id="run-1")


def test_entry_writeback_commits_global_documents_without_changing_point(
    entry: ResultEntry,
) -> None:
    entry.parameters().add_component("Q1", kind="fake/drive/a", rate=5000.0)
    point = entry.new_point("independent")
    (entry.result_path / "library.yaml").unlink()
    writer = BoundDocumentWritebackTarget(
        entry.parameters(), capture_storage(entry.parameters())
    )
    result = apply_writeback(
        (
            ParameterWriteback("Q1.rate", 6100.0, {"note": "global edit"}),
            WaveformWriteback("Q1.waveforms.pi", ConstWaveformCfg(length=0.2)),
        ),
        target=writer,
        evidence=evidence(),
    )
    assert len(result.committed) == 2
    assert entry.parameters().Q1.rate == 6100.0
    assert entry.parameters().meta("Q1.rate") == {"note": "global edit"}
    assert entry.library().snapshot().waveform_keys() == ("Q1.waveforms.pi",)
    assert point.Q1.rate == 5000.0
    assert entry.library("independent").snapshot().waveform_keys() == ()
    assert writer.point is None
    accepted = entry.ledger.get(result.event_id).event
    assert accepted.kind == "accepted"


def test_library_acceptance_keeps_audit_event_without_leaf_sources(
    point: ParameterView,
) -> None:
    writer = target(point)
    result = apply_writeback(
        (WaveformWriteback("Q1.waveforms.pi", ConstWaveformCfg(length=0.2)),),
        target=writer,
        evidence=evidence(),
    )
    path = source_path(point).parent / "library.yaml"
    from ruamel.yaml import YAML

    stored = YAML(typ="safe").load(path.read_text())
    assert "provenance" not in stored
    assert stored["components"]["Q1"]["waveforms"]["pi"]["length"] == 0.2
    events = writer.ledger.events()
    assert len(events) == 1
    assert events[0].kind == "accepted"
    assert events[0].id == result.event_id


def test_library_writeback_creates_missing_file_only_when_touched(
    point: ParameterView,
) -> None:
    storage = capture_storage(point)
    path = source_path(point).parent / "library.yaml"
    path.unlink()
    writer = target(point)
    apply_writeback(
        (ParameterWriteback("Q1.rate", 6100.0),),
        target=writer,
        evidence=evidence(),
    )
    assert not path.exists()

    result = apply_writeback(
        (WaveformWriteback("Q1.waveforms.pi", ConstWaveformCfg(length=0.2)),),
        target=writer,
        evidence=evidence(),
    )

    assert len(result.committed) == 1
    entry = ResultEntry.open(
        storage.entry_name,
        result_root=storage.result_path.parent,
        database_root=storage.database_path.parent,
    )
    assert entry.library(storage.point).snapshot().waveform_keys() == (
        "Q1.waveforms.pi",
    )


def test_writeback_appends_acceptance_after_transplanted_foreign_history(
    point: ParameterView, tmp_path: Path
) -> None:
    writer = target(point)
    foreign = ResultEntry.create(
        "foreign", result_root=tmp_path / "source", database_root=tmp_path / "db"
    )
    foreign.ledger.source_path.write_text(
        '{"format":"zcu.ledger","format_version":"1.0",'
        '"id":"56a2079c-7549-4eb7-8109-db0db068c2f7","kind":"analyzed",'
        '"at":"2026-10-06T02:00:00Z","origin":"notebook","record":null,'
        '"payload":{"analysis_kind":"prior-fit","run_ids":["run-1"],'
        '"summary":{"rate":5300.0}}}\n',
        encoding="utf-8",
    )
    history = foreign.ledger.events()
    assert [event.payload for event in history] == [
        AnalyzedPayload(
            analysis_kind="prior-fit", run_ids=("run-1",), summary={"rate": 5300.0}
        )
    ]
    writer.ledger.source_path.write_bytes(foreign.ledger.source_path.read_bytes())

    result = apply_writeback(
        (ParameterWriteback("Q1.rate", 6100.0),),
        target=writer,
        evidence=evidence(),
    )

    assert point.Q1.rate == 6100.0
    accepted = writer.ledger.get(result.event_id).event
    assert accepted.kind == "accepted"
    assert writer.ledger.events() == (*history, accepted)


@pytest.mark.parametrize("fails", [False, True])
def test_executor_returns_each_committed_value_and_failure_prefix(
    point: ParameterView, fails: bool
) -> None:
    writer = target(point)
    items = (
        ParameterWriteback("Q1.ext.fit", {"gain": 0.1}),
        ParameterWriteback("Q1.ext.fit.gain", 0.2),
    )
    if fails:
        items += (ParameterWriteback("Q1.duration", "invalid"),)
        with pytest.raises(WritebackApplyError) as caught:
            apply_writeback(items, target=writer, evidence=evidence())
        assert hasattr(caught.value, "result"), "Failure must retain confirmed values"
        result = caught.value.result
    else:
        result = apply_writeback(items, target=writer, evidence=evidence())
        assert hasattr(result, "committed"), "Executor must return confirmed values"
    assert [(item.path, item.value) for item in result.committed] == (
        []
        if fails
        else [
            ("Q1.ext.fit", {"gain": 0.1}),
            ("Q1.ext.fit.gain", 0.2),
        ]
    )
    events = writer.ledger.events()
    assert len(events) == 1
    assert events[0].id == result.event_id
    assert events[0].kind == "accepted"
    point.refresh()
    if fails:
        assert document_value(snapshot(point), "Q1.ext") == {}
    else:
        assert document_value(snapshot(point), "Q1.ext.fit.gain") == 0.2


def test_parameter_items_commit_caller_metadata_and_keep_omitted_metadata(
    point: ParameterView,
) -> None:
    writer = target(point)
    event_id = apply_writeback(
        (
            ParameterWriteback("Q1.rate", 5300.0, metadata={"stderr": 0.2}),
            ParameterWriteback("Q1.duration", 12.0),
            ParameterWriteback("general.description", "fit", metadata={}),
        ),
        target=writer,
        evidence=evidence(),
    )
    event = writer.ledger.get(event_id.event_id).event
    assert event.kind == "accepted"
    assert isinstance(event.payload, AcceptedPayload)
    assert [(write.path, write.value) for write in event.payload.writes] == [
        ("Q1.rate", 5300.0),
        ("Q1.duration", 12.0),
        ("general.description", "fit"),
    ]
    point.refresh()
    assert (point.Q1.rate, point.Q1.duration) == (5300.0, 12.0)
    assert point.meta("Q1.rate") == {"stderr": 0.2}
    assert point.meta("Q1.duration") == {"stderr": 0.5, "comment": "kept"}
    assert point.meta("general.description") == {}


def test_invalid_parameter_rolls_back_whole_group_and_metadata(
    point: ParameterView,
) -> None:
    writer = target(point)
    with pytest.raises(WritebackApplyError) as caught:
        apply_writeback(
            (
                ParameterWriteback("Q1.rate", 5300.0, metadata={"stderr": 0.2}),
                ParameterWriteback("Q1.duration", "invalid", metadata={"stderr": 1}),
                ParameterWriteback("general.description", "later"),
            ),
            target=writer,
            evidence=evidence(),
        )
    assert caught.value.applied == 0
    assert isinstance(caught.value.__cause__, ValidationError)
    assert writer.ledger.get(caught.value.event_id).event.kind == "accepted"
    point.refresh()
    assert point.Q1.rate == 5000.0
    assert point.meta("Q1.rate") == {"stderr": 9.0, "source": "old run"}
    assert point.Q1.duration == 10.0
    assert point.meta("Q1.duration") == {"stderr": 0.5, "comment": "kept"}
    assert point.description is None


def test_publish_asset_with_referencing_module_and_parameter(
    point: ParameterView,
) -> None:
    writer = target(point)
    storage = capture_storage(point)
    root = storage.database_path / "arb_waveforms"
    asset = ArbAssetWriteback(
        "optimized",
        validate_samples(
            time=[0.0, 0.25, 0.75], idata=[0.0, 0.4, 0.0], qdata=[0.0, -0.2, 0.0]
        ),
    )
    module = ModuleWriteback(
        "Q1.pulses.pi",
        PulseSpec(
            ch=0, nqz=1, freq=100.0, gain=0.2, waveform=ArbWaveformCfg(data=asset.key)
        ),
    )
    result = apply_writeback(
        (module, ParameterWriteback("Q1.rate", 6100.0), asset),
        target=writer,
        evidence=evidence(),
    )

    assert (root / "optimized.npz").is_file()
    stored = ArbWaveformDatabase.info_at(root).samples("optimized")
    np.testing.assert_array_equal(stored.time, [0.0, 0.25, 0.75])
    np.testing.assert_array_equal(stored.idata, [0.0, 0.4, 0.0])
    np.testing.assert_array_equal(stored.qdata, [0.0, -0.2, 0.0])
    assert point.Q1.rate == 6100.0
    entry = ResultEntry.open(
        storage.entry_name,
        result_root=storage.result_path.parent,
        database_root=storage.database_path.parent,
    )
    saved_module = (
        entry.library(storage.point)
        .snapshot()
        .entry_value("Q1.pulses.pi", kind="module")
    )
    assert saved_module["waveform"] == {"style": "arb", "data": "optimized"}
    assert [write.index for write in result.committed] == [2, 1, 0]
    assert [write.path for write in result.committed] == [
        "arb_waveforms/optimized",
        "Q1.rate",
        "Q1.pulses.pi",
    ]
    assert result.committed[0].value == {
        "status": "created",
        "sample_count": 3,
        "duration_us": 0.75,
    }
    accepted = writer.ledger.get(result.event_id).event.payload
    assert isinstance(accepted, AcceptedPayload)
    assert accepted.writes[2].path == "arb_waveforms/optimized"
    assert accepted.writes[2].value == {"sample_count": 3, "duration_us": 0.75}


def test_repeat_asset_is_existing_but_duplicate_keys_fail_before_acceptance(
    point: ParameterView,
) -> None:
    writer = target(point)
    root = capture_storage(point).database_path / "arb_waveforms"
    repository = ArbWaveformDatabase(root)
    repository.save("pulse", idata=[0.0, 0.4], time=[0.0, 0.75])
    path = repository.path_for("pulse")
    original = path.read_bytes()
    asset = ArbAssetWriteback("pulse", repository.bound_info().samples("pulse"))

    result = apply_writeback((asset,), target=writer, evidence=evidence())
    assert result.committed[0].value == {
        "status": "existing",
        "sample_count": 2,
        "duration_us": 0.75,
    }
    assert path.read_bytes() == original
    accepted = writer.ledger.events()

    with pytest.raises(ValueError, match="Duplicate.*pulse"):
        apply_writeback((asset, asset), target=writer, evidence=evidence())
    assert writer.ledger.events() == accepted


def test_asset_conflict_stops_whole_group_and_later_document_writes(
    point: ParameterView,
) -> None:
    writer = target(point)
    root = capture_storage(point).database_path / "arb_waveforms"
    repository = ArbWaveformDatabase(root)
    repository.save("taken", idata=[0.0, 0.4], time=[0.0, 0.75])
    original = repository.path_for("taken").read_bytes()
    proposed = validate_samples(time=[0.0, 0.75], idata=[0.0, 0.3], qdata=None)
    library_path = source_path(point).parent / "library.yaml"
    library_before = library_path.read_bytes()
    parameters_before = source_path(point).read_bytes()

    with pytest.raises(WritebackApplyError) as caught:
        apply_writeback(
            (
                ArbAssetWriteback("new_asset", proposed),
                ParameterWriteback("Q1.rate", 6100.0),
                WaveformWriteback("Q1.waveforms.base", ConstWaveformCfg(length=0.1)),
                ArbAssetWriteback("taken", proposed),
            ),
            target=writer,
            evidence=evidence(),
        )

    assert caught.value.result.committed == ()
    assert isinstance(caught.value.__cause__, ArbWaveformError)
    assert writer.ledger.get(caught.value.event_id).event.kind == "accepted"
    assert repository.list() == ["taken"]
    assert repository.path_for("taken").read_bytes() == original
    assert source_path(point).read_bytes() == parameters_before
    assert library_path.read_bytes() == library_before


def test_group_order_preserves_accepted_order_and_per_item_receipts(
    point: ParameterView,
) -> None:
    writer = target(point)
    waveform = ConstWaveformCfg(length=0.1)
    result = apply_writeback(
        (
            RecordWriteback("Q1", {"freq": 10.0}),
            WaveformWriteback("Q1.waveforms.base", waveform),
            ParameterWriteback("Q1.ext.fit", {"gain": 0.1}),
            WaveformWriteback("Q1.waveforms.base", ConstWaveformCfg(length=0.2)),
            ParameterWriteback("Q1.ext.fit.gain", 0.2),
            RecordWriteback("Q1", {"freq": 20.0}),
        ),
        target=writer,
        evidence=evidence(),
    )
    assert [(item.path, item.value) for item in result.committed[:4]] == [
        ("Q1.ext.fit", {"gain": 0.1}),
        ("Q1.ext.fit.gain", 0.2),
        ("Q1.waveforms.base", {"style": "const", "length": 0.1}),
        ("Q1.waveforms.base", {"style": "const", "length": 0.2}),
    ]
    assert [
        item.value["freq"]
        for item in result.committed[4:]
        if isinstance(item.value, dict)
    ] == [10.0, 20.0]
    event = writer.ledger.get(result.event_id).event
    assert isinstance(event.payload, AcceptedPayload)
    assert [write.path for write in event.payload.writes] == [
        "Q1",
        "Q1.waveforms.base",
        "Q1.ext.fit",
        "Q1.waveforms.base",
        "Q1.ext.fit.gain",
        "Q1",
    ]
    assert len(writer.ledger.events()) == 1
    assert [item.index for item in result.committed] == [2, 4, 1, 3, 0, 5]


def test_invalid_library_rolls_back_mixed_family_group_and_keeps_point_prefix(
    point: ParameterView,
) -> None:
    writer = target(point)
    with pytest.raises(WritebackApplyError) as caught:
        apply_writeback(
            (
                WaveformWriteback("Q1.waveforms.base", ConstWaveformCfg(length=0.1)),
                RecordWriteback("Q1", {"freq": 10.0}),
                ParameterWriteback("Q1.rate", 5300.0),
                ModuleWriteback(
                    "Q1.waveforms.wrong",
                    PulseSpec(
                        ch=0, nqz=1, freq=100.0, gain=0.1, waveform="Q1.waveforms.base"
                    ),
                ),
                ParameterWriteback("Q1.duration", 12.0),
            ),
            target=writer,
            evidence=evidence(),
        )
    assert caught.value.applied == 2
    assert [(item.path, item.value) for item in caught.value.result.committed] == [
        ("Q1.rate", 5300.0),
        ("Q1.duration", 12.0),
    ]
    point.refresh()
    assert (point.Q1.rate, point.Q1.duration) == (5300.0, 12.0)
    storage = capture_storage(point)
    library = ResultEntry.open(
        "entry",
        result_root=storage.result_path.parent,
        database_root=storage.database_path.parent,
    ).library("a")
    assert library.snapshot().document().components == {}
    assert bind_record_table(storage.result_path, "Q1").latest("run-1") is None
    assert len(writer.ledger.events()) == 1


def test_record_numpy_producer_values_reach_ledger_and_record_history(
    point: ParameterView,
) -> None:
    storage = capture_storage(point)
    writer = BoundDocumentWritebackTarget(point, storage)
    fit = {
        "stderr": np.float32(0.125),
        "counts": [np.int64(-9223372036854775808), np.uint64(18446744073709551615)],
        "values": [np.float16(0.5), {"center": np.longdouble("1.25")}],
    }
    fields = {
        "freq": np.float64(5123.25),
        "fit": fit,
        "native": [None, True, "µ", 2, 0.75],
        "dev_value": np.float32(0.125),
        "dev_unit": "V",
    }
    expected = {
        "freq": 5123.25,
        "fit": {
            "stderr": 0.125,
            "counts": [-9223372036854775808, 18446744073709551615],
            "values": [0.5, {"center": 1.25}],
        },
        "native": [None, True, "µ", 2, 0.75],
        "dev_value": 0.125,
        "dev_unit": "V",
    }
    try:
        event_id = apply_writeback(
            (RecordWriteback("Q1", fields),), target=writer, evidence=evidence()
        )
    except ValueError as error:
        raise AssertionError(
            "Record Apply must accept finite numpy producer numbers, including nested JSON"
        ) from error
    event = writer.ledger.get(event_id.event_id).event
    assert isinstance(event.payload, AcceptedPayload)
    assert [(write.path, write.value) for write in event.payload.writes] == [
        ("Q1", expected)
    ]
    row = bind_record_table(storage.result_path, "Q1").latest("run-1")
    assert row is not None
    assert datetime.fromisoformat(str(row["at"])) == datetime.fromisoformat(event.at)
    assert row == expected | {
        "component": "Q1",
        "run_id": "run-1",
        "point": "a",
        "at": row["at"],
        "source": event_id.event_id,
    }
    # Normalization must not replace values in the producer's original tree.
    assert isinstance(fields["freq"], np.float64)
    assert type(fit["stderr"]) is np.float32


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(np.float32("nan"), id="nan"),
        pytest.param(np.float64("inf"), id="positive-infinity"),
        pytest.param(np.longdouble("-inf"), id="negative-infinity"),
        pytest.param(float("nan"), id="native-nan"),
        pytest.param(
            np.longdouble(np.finfo(np.longdouble).max),
            id="finite-float-overflow",
            marks=pytest.mark.skipif(
                bool(np.finfo(np.longdouble).max <= np.finfo(np.float64).max),
                reason="longdouble has no extended range on this platform",
            ),
        ),
        pytest.param(1 + 2j, id="complex"),
        pytest.param(np.complex128(1 + 2j), id="numpy-complex"),
        pytest.param(np.bool_(True), id="numpy-bool"),
        pytest.param(np.array(1.25), id="zero-dimensional-array"),
        pytest.param(np.array([1.25]), id="array"),
        pytest.param((1, 2), id="tuple"),
        pytest.param(b"bytes", id="bytes"),
        pytest.param({1: "value"}, id="non-string-key"),
        pytest.param(object(), id="object"),
    ],
)
def test_record_invalid_producer_value_rejects_before_any_write(
    point: ParameterView, value: object
) -> None:
    storage = capture_storage(point)
    writer = BoundDocumentWritebackTarget(point, storage)
    with pytest.raises(ValueError, match="strict JSON"):
        apply_writeback(
            (
                ParameterWriteback("Q1.rate", 5300.0),
                RecordWriteback("Q1", {"fit": [{"value": value}]}),
            ),
            target=writer,
            evidence=evidence(),
        )
    assert writer.ledger.events() == ()
    assert bind_record_table(storage.result_path, "Q1").latest("run-1") is None
    point.refresh()
    assert point.Q1.rate == 5000.0
