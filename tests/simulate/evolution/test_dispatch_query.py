"""Dispatch queries observe Engine routes without advancing user timelines."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import (
    Engine,
    EnvelopeSpec,
    ModelSource,
    SecularDrive,
    SecularModel,
)
from zcu_tools.simulate.evolution.kernel import KernelContext, SegmentTable
from zcu_tools.simulate.evolution.kernels.period_table import PeriodTableKernel
from zcu_tools.simulate.routing import RowKey, Use

from ._engine import RecordingKernel, batch, folded_origin_batch, source, track
from .contract.synthetic_models import synthetic_model


@pytest.mark.sim
@pytest.mark.parametrize("family", ["period_table", "single_tone_gate"])
def test_folded_shaped_guard_is_invariant_to_time_origin(family: str):
    duration = 64.0
    if family == "period_table":
        # Fast ramp near the table's motion limit.
        envelope = EnvelopeSpec(
            "sampled", np.array([0.2, 1.0, 0.99]), np.array([0.0, 4.0, 64.0])
        )
        x = np.array([[0, 0.029], [0.029, 0]], dtype=complex)
        operators = (x, x)
        relative_phase = 0.0
    else:
        # Two independent diagonals exercise the carrier omission guard.
        envelope = EnvelopeSpec(
            "sampled", np.array([0.2, 0.6, 1.0]), np.array([0.0, 32.0, 64.0])
        )
        operators = tuple(
            np.diag(row)
            for row in (np.array([0, 3.25e-5, 0]), np.array([0, 0, 3.25e-5]))
        )
        relative_phase = np.pi / 2
    size = len(operators[0])
    model = SecularModel(
        (0,),
        "folded-origin-guard",
        np.arange(size, dtype=np.float64) * 1.125,
        np.eye(size, dtype=complex),
        tuple(
            SecularDrive(port, op, np.zeros_like(op))
            for port, op in zip(("a", "b"), operators, strict=True)
        ),
        np.zeros((size, size)),
        np.zeros((size, size)),
    )
    initial = np.eye(size, dtype=np.complex128) / size
    families = ("t4", family, "dop853")
    decisions = []
    with (
        closing(ModelSource(initial, lambda _: model)) as src,
        closing(Engine(1, backend="cpu")) as engine,
    ):
        for shift in (0.0, 137.0):
            # Reuse one preparation so the candidate can win its cold quote.
            timeline = folded_origin_batch(
                np.repeat(initial[None], 32, axis=0),
                envelope,
                duration,
                shift=shift,
                relative_phase=relative_phase,
            )
            rows = routing.inspect_dispatch(
                engine, src, (timeline,), families=families, budget=0.01
            ).rows
            outcomes = {
                (
                    next(c.guard for c in row.candidates if c.family == family),
                    row.family,
                )
                for row in rows
            }
            (decision,) = outcomes
            if decision[0] == "deferred":
                result = routing.evolve(
                    engine, src, (timeline,), families=families, budget=0.01
                )
                (played,) = result.paths.segments_by_kernel
                decisions.append(("played", played))
            else:
                assert decision[0] in {"accepted", "rejected"}
                decisions.append(decision)
    assert decisions[0] == decisions[1]


def test_query_matches_evolve_and_maps_split_rows_to_batches_and_points():
    first = replace(
        batch(2, duration=3.0),
        points=np.array([9, 4]),
        segment_boundaries=((1.0,), (2.0,)),
    )
    second = replace(batch(1, duration=2.0), points=np.array([17]))
    with closing(source()) as src, closing(Engine(1)) as engine:
        query = routing.inspect_dispatch(engine, src, (first, second))
        result = routing.evolve(engine, src, (first, second), telemetry=True)
    assert [
        (
            row.key.batch_index,
            row.key.point_id,
            row.key.segment_index,
            row.start_ns,
            row.duration_ns,
        )
        for row in query.rows
    ] == [
        (0, 9, 0, 0.0, 1.0),
        (0, 9, 1, 1.0, 2.0),
        (0, 4, 0, 0.0, 2.0),
        (0, 4, 1, 2.0, 1.0),
        (1, 17, 0, 0.0, 2.0),
    ]
    assert {row.family for row in query.rows} == set(result.paths.segments_by_kernel)
    assert len(query.rows) == result.paths.segments_by_kernel["t4"]
    for row in query.rows:
        assert row.status == "selected"
        assert [(c.family, c.guard) for c in row.candidates] == [("t4", "accepted")]
        assert row.candidates[0].scheduling_cost is not None
        assert row.candidates[0].scheduling_cost >= 0


def test_later_short_circuit_keeps_an_earlier_guard_rejection():
    count = 2
    pulse = track(
        count,
        EnvelopeSpec("sampled", np.array([0.2, 1.0]), np.array([0.0, 20.0])),
        duration=20.0,
    )
    # A low carrier rejects RWA independent of the sampled spot comparison.
    timeline = replace(
        batch(count, duration=20.0),
        tracks=(pulse, replace(pulse, frequency_ghz=np.full(count, 0.03))),
    )
    with (
        closing(source()) as src,
        closing(Engine(1, backend="cpu")) as engine,
    ):
        query = routing.inspect_dispatch(
            engine, src, (timeline,), families=("multitone_rwa", "dop853")
        )
    assert len(query.rows) == count
    for row in query.rows:
        assert row.family == "dop853"
        assert {c.family: c.guard for c in row.candidates} == {
            "multitone_rwa": "rejected",
            "dop853": "accepted",
        }


@pytest.mark.parametrize("count", [1, 2])
def test_floquet_query_runs_shared_guard_but_defers_local_frame(count):
    model = synthetic_model()
    model = replace(
        model,
        rates_per_ns=model.rates_per_ns * 0.001,
        dephasing_per_ns=model.dephasing_per_ns * 0.001,
        drives=tuple(
            replace(
                d,
                in_phase_ghz=d.in_phase_ghz * 0.1,
                quadrature_ghz=d.quadrature_ghz * 0.1,
            )
            for d in model.drives
        ),
    )
    strong = replace(
        track(count, EnvelopeSpec("constant"), duration=1.1),
        frequency_ghz=np.full(count, 3.7),
        amplitude=np.full(count, 0.1),
    )
    probe = replace(
        strong, frequency_ghz=np.full(count, 0.11), amplitude=np.full(count, 0.002)
    )
    timeline = replace(batch(count, duration=1.1), tracks=(strong, probe))
    with (
        closing(
            ModelSource(np.eye(3, dtype=np.complex128) / 3, lambda level: model)
        ) as src,
        closing(Engine(1)) as engine,
    ):
        query = routing.inspect_dispatch(
            engine, src, (timeline,), families=("floquet",)
        )
        if count == 2:
            evolved = routing.evolve(
                engine, src, (timeline,), telemetry=True, families=("floquet",)
            )
            assert evolved.paths.segments_by_kernel == {"floquet": count}
    assert len(query.rows) == count
    for row in query.rows:
        (candidate,) = row.candidates
        assert candidate.family == "floquet"
        assert candidate.scheduling_cost is not None
        if count == 1:
            assert row.status == "deferred" and row.family is None
            assert candidate.guard == "deferred"
        else:
            assert row.status == "selected" and row.family == "floquet"
            assert candidate.guard == "accepted"


_PLATEAU_FAMILIES = ("dyson", "single_tone_rwa", "floquet_period", "t6")


def _priced_plateaus(frequencies, *, size=21, duration=20.0, gain=0.01, grouped=False):
    model = synthetic_model(size)
    if grouped:
        model = replace(
            model,
            coherence_groups=(((0, 1, 0.01 + 0j), (1, 2, 0.01 + 0j)),),
        )
    count = len(frequencies)
    pulse = replace(
        track(count, EnvelopeSpec("constant"), duration=duration),
        frequency_ghz=frequencies,
        amplitude=np.full(count, gain),
        phase_rad=np.linspace(0, 6, count),
    )
    timeline = replace(batch(count, duration=duration), tracks=(pulse,))
    return ModelSource(
        np.eye(size, dtype=np.complex128) / size, lambda level: model
    ), timeline


@pytest.mark.parametrize(
    ("frequencies", "winner"),
    [
        (np.full(40, 0.6), "floquet_period"),
        (np.linspace(0.55, 0.65, 40), "single_tone_rwa"),
    ],
    ids=("shared-carrier-phase-sweep", "distinct-carrier-sweep"),
)
def test_plateau_order_accounts_for_period_key_reuse(frequencies, winner):
    src, timeline = _priced_plateaus(frequencies)
    # Use recording guards so only dispatch, not kernel admission, sets the order.
    kernels = tuple(RecordingKernel(name) for name in _PLATEAU_FAMILIES)
    with closing(src), closing(Engine(1, backend="cpu", kernels=kernels)) as engine:
        query = routing.inspect_dispatch(engine, src, (timeline,))
    assert {row.family for row in query.rows} == {winner}


@pytest.mark.parametrize(
    "suffix_shares_prefix_key", [False, True], ids=["sparse", "shared"]
)
def test_plateau_quote_counts_executions_within_each_prefix_and_suffix_schedule(
    suffix_shares_prefix_key: bool,
):
    count, duration = 40, 20.0
    frequencies = np.full(count, 0.6)
    if not suffix_shares_prefix_key:
        frequencies[1:] = np.linspace(0.61, 0.71, count - 1)
    src, suffix = _priced_plateaus(frequencies, duration=duration)
    (pulse,) = suffix.tracks
    prefix = replace(
        pulse, frequency_ghz=np.full(count, 0.6), phase_rad=np.zeros(count)
    )
    suffix = replace(
        suffix,
        tracks=(prefix, replace(pulse, start_ns=np.full(count, duration))),
        end_ns=np.full(count, 2 * duration),
    )
    kernels = {name: RecordingKernel(name) for name in _PLATEAU_FAMILIES}
    with (
        closing(src),
        closing(Engine(1, backend="cpu", kernels=tuple(kernels.values()))) as engine,
    ):
        routing.evolve(engine, src, (suffix,))

    played = {
        name: [
            float(start)
            for table, rows, _ in kernel.calls
            for start in table.start_ns[rows]
        ]
        for name, kernel in kernels.items()
    }
    assert played["single_tone_rwa"].count(0.0) == 1
    assert sum(starts.count(0.0) for starts in played.values()) == 1
    assert played["floquet_period"] == (
        [duration] * count if suffix_shares_prefix_key else []
    )
    assert sum(starts.count(duration) for starts in played.values()) == count


def test_high_carrier_period_build_is_amortized_without_bath_transfer():
    kernels = tuple(RecordingKernel(name) for name in _PLATEAU_FAMILIES)
    for count, winner in ((1, "single_tone_rwa"), (64, "floquet_period")):
        src, timeline = _priced_plateaus(
            np.full(count, 1.3), size=24, duration=10.0, gain=1e-4
        )
        with closing(src), closing(Engine(1, backend="cpu", kernels=kernels)) as engine:
            query = routing.inspect_dispatch(engine, src, (timeline,))
        assert {row.family for row in query.rows} == {winner}


@pytest.mark.parametrize("registered", [True, False])
def test_unavailable_cheaper_rwa_does_not_displace_shared_dyson(registered):
    src, timeline = _priced_plateaus(
        np.linspace(0.039, 0.041, 100), size=24, duration=950.0, gain=1e-7
    )
    kernels = tuple(
        RecordingKernel(name, accepts=name != "single_tone_rwa")
        for name in _PLATEAU_FAMILIES
        if registered or name != "single_tone_rwa"
    )
    with closing(src), closing(Engine(1, backend="cpu", kernels=kernels)) as engine:
        query = routing.inspect_dispatch(engine, src, (timeline,))
        result = routing.evolve(engine, src, (timeline,))
    assert {row.family for row in query.rows} == {"dyson"}
    assert result.paths.segments_by_kernel == {"dyson": 100}


def test_shared_dyson_counts_coherence_in_the_playback_basis():
    dc = synthetic_model(24)
    basis = np.eye(24, dtype=complex)
    basis[:2, :2] = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    shifted = replace(dc, level=(1,), identity="rotated", eigenvectors=basis)
    initial = np.zeros((24, 24), dtype=complex)
    initial[0, 0] = 1
    src = ModelSource(initial, lambda level: shifted if level == (1,) else dc)
    pulse = replace(
        track(200, EnvelopeSpec("constant"), duration=950.0),
        frequency_ghz=np.linspace(0.59, 0.61, 200),
        amplitude=np.full(200, 1e-7),
    )
    timeline = batch(200, duration=950.0)
    timeline = replace(
        timeline,
        tracks=(pulse,),
        flux=replace(timeline.flux, level=np.ones((200, 1), dtype=np.int64)),
    )
    kernels = tuple(RecordingKernel(name) for name in _PLATEAU_FAMILIES)
    with closing(src), closing(Engine(1, backend="cpu", kernels=kernels)) as engine:
        query = routing.inspect_dispatch(engine, src, (timeline,))
    assert {row.family for row in query.rows} == {"single_tone_rwa"}


def test_dyson_reprices_again_when_the_first_losers_leave():
    class SelectiveDyson(RecordingKernel):
        def guard(self, table, rows, context):
            return table.timeline[rows] < 120

    src, timeline = _priced_plateaus(
        np.linspace(0.59, 0.61, 200), size=24, duration=950.0, gain=1e-7
    )
    # After guard rejection only the 60 stronger drives still prefer Dyson.
    # Charging those 60 alone reverses their choice as well.
    gains = np.full(200, 1e-7)
    gains[60:120] = 0.01
    timeline = replace(timeline, tracks=(replace(timeline.tracks[0], amplitude=gains),))
    kernels = (
        SelectiveDyson("dyson"),
        *(RecordingKernel(name) for name in _PLATEAU_FAMILIES[1:]),
    )
    with closing(src), closing(Engine(1, backend="cpu", kernels=kernels)) as engine:
        query = routing.inspect_dispatch(engine, src, (timeline,))
    assert {row.family for row in query.rows} == {"single_tone_rwa"}
    assert all(row.candidates[0].family == "dyson" for row in query.rows)


def test_direct_plateau_competes_outside_sub_ghz_band():
    src, timeline = _priced_plateaus(
        np.array([1.3]), size=24, duration=8.0, gain=1e-4, grouped=True
    )
    kernels = tuple(RecordingKernel(name) for name in _PLATEAU_FAMILIES)
    with closing(src), closing(Engine(1, backend="cpu", kernels=kernels)) as engine:
        query = routing.inspect_dispatch(engine, src, (timeline,))
    (row,) = query.rows
    assert row.family == "t6"
    assert row.candidates[0].family == "t6"


@pytest.mark.parametrize("count", [201, 401])
def test_only_accepted_plateaus_can_amortize_dyson(count):
    class SelectiveDyson(RecordingKernel):
        def guard(self, table, rows, context):
            return table.timeline[rows] < 8

    src, timeline = _priced_plateaus(
        np.linspace(0.59, 0.61, count), size=32, duration=950.0, gain=1e-6
    )
    kernels = (
        SelectiveDyson("dyson"),
        *(RecordingKernel(name) for name in _PLATEAU_FAMILIES[1:]),
    )
    with closing(src), closing(Engine(1, backend="cpu", kernels=kernels)) as engine:
        query = routing.inspect_dispatch(engine, src, (timeline,))
        result = routing.evolve(engine, src, (timeline,))
    assert {row.family for row in query.rows} == {"single_tone_rwa"}
    assert result.paths.segments_by_kernel == {"single_tone_rwa": count}
    assert [row.candidates[0].guard for row in query.rows] == ["accepted"] * 8 + [
        "rejected"
    ] * (count - 8)


def test_weak_long_plateaus_retain_dyson_when_period_keys_are_distinct():
    src, timeline = _priced_plateaus(
        np.linspace(0.59, 0.61, 200), size=32, duration=950.0, gain=1e-6
    )
    kernels = tuple(RecordingKernel(name) for name in _PLATEAU_FAMILIES)
    with closing(src), closing(Engine(1, backend="cpu", kernels=kernels)) as engine:
        query = routing.inspect_dispatch(engine, src, (timeline,))
    assert {row.family for row in query.rows} == {"dyson"}


def test_dyson_quote_does_not_share_uncertified_inputs_after_different_waits():
    count, duration = 200, 950.0
    src, start_zero = _priced_plateaus(
        np.linspace(0.59, 0.61, count), size=32, duration=duration, gain=1e-6
    )
    (pulse,) = start_zero.tracks
    waits = np.arange(1.0, count + 1)
    delayed = replace(
        start_zero,
        tracks=(replace(pulse, start_ns=waits),),
        end_ns=waits + duration,
    )
    kernels = tuple(RecordingKernel(name) for name in (*_PLATEAU_FAMILIES, "t4"))
    with closing(src), closing(Engine(1, backend="cpu", kernels=kernels)) as engine:
        common = routing.inspect_dispatch(engine, src, (start_zero,))
        unshared = routing.inspect_dispatch(engine, src, (delayed,))
    assert {row.family for row in common.rows} == {"dyson"}
    driven = [row for row in unshared.rows if row.start_ns > 0]
    assert len(driven) == count
    assert {row.status for row in driven} == {"selected"}
    assert "dyson" not in {row.family for row in driven}


@pytest.mark.parametrize("count", [10, 40])
def test_priced_plateaus_compare_dyson_to_remaining_guards(count):
    src, timeline = _priced_plateaus(np.full(count, 0.6))
    kernels = tuple(
        RecordingKernel(name, accepts=name == "t6") for name in _PLATEAU_FAMILIES
    )
    with closing(src), closing(Engine(1, backend="cpu", kernels=kernels)) as engine:
        query = routing.inspect_dispatch(engine, src, (timeline,))
    for row in query.rows:
        assert row.family == "t6"
        assert row.candidates[0].family == "floquet_period"
        assert {
            candidate.family
            for candidate in row.candidates
            if candidate.guard == "rejected"
        } == {"floquet_period", "single_tone_rwa"} | (
            {"dyson"} if count == 40 else set()
        )


def test_plateau_pricing_preserves_family_and_segment_pins():
    count = 40
    src, timeline = _priced_plateaus(np.full(count, 0.6))
    kernels = tuple(RecordingKernel(name) for name in _PLATEAU_FAMILIES)
    with closing(src), closing(Engine(1, backend="cpu", kernels=kernels)) as engine:
        fixed = routing.inspect_dispatch(engine, src, (timeline,), families=("dyson",))
        whitelisted = routing.inspect_dispatch(
            engine, src, (timeline,), families=("floquet_period", "dyson")
        )
        pinned = routing.evolve(
            engine, src, (timeline,), routes={RowKey(0, 0, 0): Use("dyson")}
        )
    assert {row.family for row in fixed.rows} == {"dyson"}
    assert {row.family for row in whitelisted.rows} == {"dyson"}
    assert all(
        [(c.family, c.guard) for c in row.candidates]
        == [("dyson", "accepted"), ("floquet_period", "untested_after_short_circuit")]
        for row in whitelisted.rows
    )
    assert pinned.paths.segments_by_kernel == {"dyson": 1, "floquet_period": count - 1}


def test_query_marks_candidates_after_an_accepted_guard_as_untested():
    pulse = replace(track(2, EnvelopeSpec("constant")), amplitude=np.full(2, 1e-6))
    timeline = replace(batch(2), tracks=(pulse,))
    with closing(source()) as src, closing(Engine(1)) as engine:
        query = routing.inspect_dispatch(engine, src, (timeline,))
    for row in query.rows:
        assert row.family == "dyson"
        assert row.candidates[0].guard == "accepted"
        assert row.candidates[1:]
        assert all(
            c.guard == "untested_after_short_circuit" for c in row.candidates[1:]
        )
        assert all(c.scheduling_cost is None for c in row.candidates[1:])


class _PeriodTableOffer(RecordingKernel):
    """Keep physical key equivalence while substituting numerical admission."""

    def prepare_keys(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> NDArray[np.void]:
        return PeriodTableKernel().prepare_keys(table, rows, context)


def _priced_shaped(frequencies, gains):
    count, duration = len(gains), 16.0
    times = np.linspace(0, duration, 33)
    envelope = EnvelopeSpec(
        "sampled", np.exp(-0.5 * ((times - 8) / 3.5) ** 2).astype(complex), times
    )
    pulse = replace(
        track(count, envelope, duration=duration),
        frequency_ghz=frequencies,
        amplitude=gains,
        phase_rad=np.linspace(0, 2 * np.pi, count, endpoint=False),
    )
    model = replace(synthetic_model(20), energies_ghz=np.linspace(0, 32, 20))
    initial = (np.eye(20) / 20).astype(np.complex128)
    timeline = replace(batch(count, duration=duration), tracks=(pulse,))
    return ModelSource(initial, lambda _: model), timeline


@pytest.mark.parametrize(
    ("sweep", "admit_period", "families", "expected"),
    [
        pytest.param("gain", True, None, ("period_table",), id="shared-band"),
        pytest.param("carrier", True, None, ("shaped_sambe",), id="separate-bands"),
        pytest.param("phase", True, None, ("shaped_sambe",), id="shared-sambe"),
        pytest.param("sparse", True, None, ("shaped_sambe",), id="one-distinct-key"),
        pytest.param(
            "gain", False, None, ("period_table", "shaped_sambe"), id="period-refusal"
        ),
        pytest.param(
            "gain", True, ("shaped_sambe",), ("shaped_sambe",), id="sambe-pin"
        ),
    ],
)
def test_gaussian_cost_order_uses_physical_preparation_reuse(
    sweep: str,
    admit_period: bool,
    families: tuple[str, ...] | None,
    expected: tuple[str, ...],
) -> None:
    count = 96
    gains = (
        np.full(count, 0.00046)
        if sweep in ("phase", "sparse")
        else np.linspace(0.00041, 0.00048, count)
    )
    if sweep == "sparse":
        gains[-1] = 0.00048
    frequencies = (
        np.linspace(7.15, 7.25, count) if sweep == "carrier" else np.full(count, 7.2)
    )
    src, timeline = _priced_shaped(frequencies, gains)
    kernels = (
        _PeriodTableOffer("period_table", accepts=admit_period),
        RecordingKernel("shaped_sambe"),
        RecordingKernel("dop853"),
    )
    with (
        closing(src),
        closing(Engine(1, kernels=kernels, backend="cpu")) as engine,
    ):
        inspection = routing.inspect_dispatch(
            engine, src, (timeline,), families=families
        )

    assert len(inspection.rows) == count
    assert {row.family for row in inspection.rows} == {expected[-1]}
    for row in inspection.rows:
        assert (
            tuple(
                candidate.family
                for candidate in row.candidates
                if candidate.guard in ("rejected", "accepted")
            )
            == expected
        )
        assert {c.family: c.guard for c in row.candidates}[expected[-1]] == "accepted"


def test_shaped_spectral_quote_excludes_explicit_non_sambe_users():
    count = 96
    gains = np.tile(np.linspace(0.00041, 0.00048, count), 2)
    src, timeline = _priced_shaped(np.full(len(gains), 7.2), gains)
    kernels = (
        _PeriodTableOffer("period_table"),
        RecordingKernel("shaped_sambe"),
        RecordingKernel("dop853"),
    )
    with closing(src), closing(Engine(1, kernels=kernels, backend="cpu")) as engine:
        result = routing.evolve(
            engine,
            src,
            (timeline,),
            routes={
                RowKey(0, point, 0): Use("dop853") for point in range(count, 2 * count)
            },
        )
    assert result.paths.segments_by_kernel == {"period_table": count, "dop853": count}
