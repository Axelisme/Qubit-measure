"""Physical feature inputs produce absolute-time evolution tracks."""

from contextlib import closing

import numpy as np
import pytest
from zcu_tools.simulate.evolution import (
    EnvelopeSpec,
    FluxExpansion,
    FluxTerm,
    FluxWaveform,
    ModelSource,
    SecularDrive,
    SecularModel,
    TimelineBatch,
    physical_input,
    read_physical_input,
    segment_spans,
)

from tools.family_pareto_features import FeaturePulse, feature_batch
from tools.family_pareto_scenarios import make_real_inputs


def test_physical_pulses_set_matrix_element_detuning_phase_and_idle_support() -> None:
    # E2-E1 = 1.25 GHz; its exp(-iθ) coefficient per gain is (0.6+0.2)/2.
    x = np.zeros((3, 3), dtype=complex)
    y = np.zeros_like(x)
    x[2, 1] = x[1, 2] = 0.6
    y[2, 1], y[1, 2] = -0.2j, 0.2j
    model = SecularModel(
        (3,),
        "physical-feature-fixture",
        np.array([0.0, 0.5, 1.75]),
        np.eye(3, dtype=complex),
        (SecularDrive("charge", x, y),),
        np.zeros((3, 3)),
        np.zeros((3, 3)),
    )
    shaped = EnvelopeSpec("sampled", np.array([0, 1, 0], complex), np.array([0, 2, 4]))
    constant = EnvelopeSpec("constant")
    pulses = (
        FeaturePulse("charge", (1, 2), 0.1, -0.125, 0.3, 0.0, 4.0, shaped),
        FeaturePulse("charge", (1, 2), 0.2, 0.25, -0.8, 7.0, 3.0, constant),
    )
    with closing(
        ModelSource(
            np.diag(np.full(3, 1 / 3, dtype=np.complex128)), lambda level: model
        )
    ) as source:
        batch = feature_batch(source, pulses, level=(3,), end_ns=12.0)

    first, second = batch.tracks
    np.testing.assert_allclose([first.amplitude[0], second.amplitude[0]], [0.25, 0.5])
    np.testing.assert_array_equal(
        [first.frequency_ghz[0], second.frequency_ghz[0]], [1.125, 1.5]
    )
    np.testing.assert_array_equal(
        [first.phase_rad[0], second.phase_rad[0]], [0.3, -0.8]
    )
    assert first.envelopes[first.envelope_index[0]].identity == shaped.identity
    assert second.envelopes[second.envelope_index[0]].identity == constant.identity
    np.testing.assert_array_equal(batch.flux.level, [[3]])
    assert tuple(segment_spans(batch)[0]) == ((0, 4), (4, 7), (7, 10), (10, 12))


def test_continuous_flux_batch_round_trips_waveform_and_hamiltonian() -> None:
    field = np.array([[0, 0.5], [0.5, 0]], dtype=complex)
    model = SecularModel(
        (0,),
        "continuous-feature-fixture",
        np.array([0.0, 1.0]),
        np.eye(2, dtype=complex),
        (),
        np.zeros((2, 2)),
        np.zeros((2, 2)),
    )
    expansion = FluxExpansion(np.diag([0.0, 1.0]), (FluxTerm(0, "sin_2pi", field),))
    waveform = FluxWaveform(
        np.array([0, 3]), np.array([0.0, 2.0, 7.0]), np.array([[0.0], [0.01], [0.025]])
    )
    with closing(
        ModelSource(np.diag([1.0, 0.0]), lambda _: model, expansion)
    ) as source:
        batch = feature_batch(
            source, (), level=(0,), end_ns=7.0, flux_waveform=waveform
        )
        restored = read_physical_input(physical_input(source, batch))

    with closing(restored.source) as decoded:
        samples = restored.batch.flux_waveform
        assert samples is not None
        np.testing.assert_array_equal(samples.time_ns, [0.0, 2.0, 7.0])
        np.testing.assert_array_equal(samples.flux[:, 0], [0.0, 0.01, 0.025])
        assert tuple(segment_spans(restored.batch)[0]) == ((0.0, 7.0),)
        physics = decoded.flux_expansion()
        np.testing.assert_array_equal(physics.static, [[0.0, 0.0], [0.0, 1.0]])
        (term,) = physics.terms
        assert (term.loop, term.kind) == (0, "sin_2pi")
        np.testing.assert_array_equal(term.matrix, [[0, 0.5], [0.5, 0]])


def test_scan_points_keep_complete_independent_pulse_coordinates() -> None:
    model = SecularModel(
        (0,),
        "feature-scan-fixture",
        np.array([0.0, 1.0]),
        np.eye(2, dtype=complex),
        (
            SecularDrive(
                "x",
                np.array([[0, 2], [2, 0]], dtype=complex),
                np.zeros((2, 2), complex),
            ),
        ),
        np.zeros((2, 2)),
        np.zeros((2, 2)),
    )
    plateau = EnvelopeSpec("constant")
    shaped = EnvelopeSpec("sampled", np.array([0, 1], complex), np.array([0, 1]))
    with closing(
        ModelSource(np.diag(np.array([1.0, 0.0], complex)), lambda level: model)
    ) as source:
        batch = feature_batch(
            source,
            (FeaturePulse("x", (0, 1), 0.1, -0.2, 0.3, 0.0, 2.0, plateau),),
            additional_points=(
                (FeaturePulse("x", (0, 1), 0.2, 0.4, 0.7, 1.0, 3.0, shaped),),
            ),
            level=(0,),
            end_ns=5.0,
        )

    (track,) = batch.tracks
    np.testing.assert_array_equal(batch.points, [0, 1])
    np.testing.assert_array_equal(track.frequency_ghz, [0.8, 1.4])
    np.testing.assert_array_equal(track.amplitude, [0.1, 0.2])
    np.testing.assert_array_equal(track.phase_rad, [0.3, 0.7])
    assert [track.envelopes[i].identity for i in track.envelope_index] == [
        plateau.identity,
        shaped.identity,
    ]
    assert segment_spans(batch) == (((0, 2), (2, 5)), ((0, 1), (1, 4), (4, 5)))


def test_period_table_band_reuse_builds_independent_resonant_gaussians() -> None:
    model, batch = _built_feature("feature_period_table_band_reuse")
    (track,) = batch.tracks
    (drive,) = model.drives
    assert track.port == drive.name == "charge"
    matrix_element = _ground_transition_element_ghz(drive, 3)
    np.testing.assert_allclose(
        track.amplitude * matrix_element, np.linspace(0.00050, 0.00043, 96)
    )
    gap_ghz = model.energies_ghz[3] - model.energies_ghz[0]
    np.testing.assert_allclose(track.frequency_ghz, gap_ghz, atol=1e-12, rtol=0)
    assert abs(gap_ghz - 7.24184234) < 1e-8
    np.testing.assert_array_equal(batch.points, np.arange(96))
    assert segment_spans(batch) == (((0, 16),),) * 96
    np.testing.assert_allclose(
        track.phase_rad[[0, 1, 95]], [0, 2.39996322, 1.8018348415349124]
    )
    envelopes = [track.envelopes[i] for i in track.envelope_index]
    assert len({env.identity for env in envelopes[:8]}) == 8
    assert [env.identity for env in envelopes] == [
        env.identity for env in envelopes[:8]
    ] * 12
    np.testing.assert_array_equal(envelopes[0].sample_ns, np.linspace(0, 16, 33))
    np.testing.assert_allclose(
        envelopes[0].samples[[0, 16, 32]], [0.1353352832366127, 1, 0.1353352832366127]
    )


def _built_feature(
    name: str, level: tuple[int, ...] = (0,)
) -> tuple[SecularModel, TimelineBatch]:
    (item,) = make_real_inputs(name)
    scene = item.build()
    with closing(scene.source):
        return scene.source.model(level), scene.batch


def _ground_transition_element_ghz(drive: SecularDrive, upper: int) -> float:
    return float(
        abs(drive.in_phase_ghz[upper, 0] + 1j * drive.quadrature_ghz[upper, 0]) / 2
    )


def test_common_frame_builds_two_same_port_plateaus_at_the_shot_origin() -> None:
    model, batch = _built_feature("feature_common_frame_same_port")
    pump, probe = batch.tracks
    (drive,) = model.drives
    assert pump.port == probe.port == drive.name == "charge"
    matrix_element = _ground_transition_element_ghz(drive, 1)
    np.testing.assert_allclose(
        [pump.amplitude[0] * matrix_element, probe.amplitude[0] * matrix_element],
        [0.0005, 0.00005],
    )
    gap = model.energies_ghz[1] - model.energies_ghz[0]
    np.testing.assert_allclose(
        [pump.frequency_ghz[0] - gap, probe.frequency_ghz[0] - gap],
        [0.0, 0.05],
        atol=1e-12,
    )
    assert segment_spans(batch) == (((0, 32),),)
    for track in (pump, probe):
        np.testing.assert_array_equal(track.phase_rad, [0.0])
        assert track.envelopes[track.envelope_index[0]].kind == "constant"


@pytest.mark.parametrize(
    (
        "name",
        "stokes_coupling_ghz",
        "probe_coupling_ghz",
        "probe_offset_bounds_ghz",
        "point_count",
        "duration_ns",
    ),
    [
        (
            "feature_floquet_integer_stark_short",
            0.00004,
            0.000002,
            (-0.0500000188, 0.0499999812),
            96,
            5.644,
        ),
        (
            "feature_floquet_integer_stark_long",
            1.2e-6,
            1e-7,
            (-0.005186614, 0.005186614),
            32,
            192.804,
        ),
    ],
)
def test_floquet_integer_stark_builds_one_same_port_frame_scan(
    name: str,
    stokes_coupling_ghz: float,
    probe_coupling_ghz: float,
    probe_offset_bounds_ghz: tuple[float, float],
    point_count: int,
    duration_ns: float,
) -> None:
    model, batch = _built_feature(name)
    stokes, probe = batch.tracks
    (drive,) = model.drives
    assert stokes.port == probe.port == drive.name == "charge"
    energies = model.energies_ghz
    np.testing.assert_allclose(stokes.frequency_ghz - (energies[3] - energies[2]), -0.1)
    np.testing.assert_allclose(
        probe.frequency_ghz - (energies[3] - energies[0]),
        np.linspace(*probe_offset_bounds_ghz, point_count),
        atol=1e-12,
        rtol=0,
    )
    stokes_element = abs(drive.in_phase_ghz[3, 2] + 1j * drive.quadrature_ghz[3, 2]) / 2
    np.testing.assert_allclose(stokes.amplitude * stokes_element, stokes_coupling_ghz)
    np.testing.assert_allclose(
        probe.amplitude * _ground_transition_element_ghz(drive, 3), probe_coupling_ghz
    )
    assert np.all(abs(stokes.amplitude) > abs(probe.amplitude))
    np.testing.assert_array_equal(batch.points, np.arange(point_count))
    assert segment_spans(batch) == (((0, duration_ns),),) * point_count
    for track in (stokes, probe):
        np.testing.assert_array_equal(track.phase_rad, np.zeros(point_count))
        assert all(track.envelopes[i].kind == "constant" for i in track.envelope_index)


def test_multitone_gate_builds_phase_scanned_gaussians_on_distinct_ports() -> None:
    model, batch = _built_feature("feature_multitone_gate_phase_reuse")
    np.testing.assert_array_equal(batch.points, np.arange(192))
    assert segment_spans(batch) == (((0, 24),),) * 192
    assert tuple(track.port for track in batch.tracks) == ("charge", "charge_2")
    gap = model.energies_ghz[1] - model.energies_ghz[0]

    for track, drive, detuning, phases in zip(
        batch.tracks,
        model.drives,
        (0.0, 0.05),
        ((0.0, 2.39996322, 6.003632903069786), (0.0, 3.51296322, 4.958332458963824)),
        strict=True,
    ):
        assert track.port == drive.name
        matrix_element = _ground_transition_element_ghz(drive, 1)
        np.testing.assert_allclose(track.amplitude * matrix_element, 0.0025)
        np.testing.assert_allclose(track.frequency_ghz - gap, detuning, atol=1e-12)
        np.testing.assert_allclose(track.phase_rad[[0, 1, -1]], phases, atol=1e-12)
        assert len(np.unique(track.phase_rad)) == 192
        envelopes = [track.envelopes[i] for i in track.envelope_index]
        assert len({env.identity for env in envelopes}) == 1
        np.testing.assert_array_equal(envelopes[0].sample_ns, np.linspace(0, 24, 33))
        np.testing.assert_allclose(
            envelopes[0].samples[[0, 16, 32]],
            [0.1353352832366127, 1, 0.1353352832366127],
        )


def test_single_tone_gate_builds_long_resonant_gaussians_with_distinct_phases() -> None:
    model, batch = _built_feature("feature_single_tone_gate_long_reuse")
    (track,) = batch.tracks
    (drive,) = model.drives
    assert track.port == drive.name == "charge"
    matrix_element = _ground_transition_element_ghz(drive, 1)
    np.testing.assert_allclose(track.amplitude * matrix_element, 0.0005)
    np.testing.assert_allclose(
        track.frequency_ghz,
        model.energies_ghz[1] - model.energies_ghz[0],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_array_equal(batch.points, np.arange(96))
    assert segment_spans(batch) == (((0, 384),),) * 96
    np.testing.assert_allclose(
        track.phase_rad[[0, 1, 95]], [0, 2.39996322, 1.8018348415349124]
    )
    assert len(np.unique(track.phase_rad)) == 96
    envelopes = [track.envelopes[i] for i in track.envelope_index]
    assert len({env.identity for env in envelopes}) == 1
    np.testing.assert_array_equal(envelopes[0].sample_ns, np.linspace(0, 384, 33))
    np.testing.assert_allclose(
        envelopes[0].samples[[0, 16, 32]], [0.1353352832366127, 1, 0.1353352832366127]
    )


def test_dyson_detuning_sweep_builds_independent_weak_plateaus() -> None:
    model, batch = _built_feature("feature_dyson_detuning_sweep")
    (track,) = batch.tracks
    (drive,) = model.drives
    assert track.port == drive.name == "charge"
    matrix_element = _ground_transition_element_ghz(drive, 1)
    np.testing.assert_allclose(track.amplitude * matrix_element, 0.00015)
    gap_ghz = model.energies_ghz[1] - model.energies_ghz[0]
    np.testing.assert_allclose(
        track.frequency_ghz - gap_ghz, np.linspace(0.025, 0.075, 96)
    )
    np.testing.assert_array_equal(batch.points, np.arange(96))
    assert segment_spans(batch) == (((0, 32),),) * 96
    assert all(track.envelopes[i].kind == "constant" for i in track.envelope_index)
    np.testing.assert_allclose(
        track.phase_rad[[0, 1, 95]], [0, 2.39996322, 1.8018348415349124]
    )


def test_multitone_rwa_ftf_scan_builds_aligned_weak_resonant_gaussians() -> None:
    model, batch = _built_feature("feature_multitone_rwa_ftf_gaussian_scan", (0, 0, 0))
    f1, f2 = batch.tracks
    assert (f1.port, f2.port) == ("f1_charge", "f2_charge")
    np.testing.assert_array_equal(batch.points, np.arange(24))
    assert segment_spans(batch) == (((0, 100),),) * 24
    for track, upper in ((f1, 2), (f2, 1)):
        drive = next(drive for drive in model.drives if drive.name == track.port)
        element = _ground_transition_element_ghz(drive, upper)
        np.testing.assert_allclose(
            track.amplitude * element, np.linspace(0.00015, 0.0000375, 24)
        )
        gap_ghz = model.energies_ghz[upper] - model.energies_ghz[0]
        np.testing.assert_allclose(track.frequency_ghz, gap_ghz, atol=1e-12, rtol=0)
        np.testing.assert_allclose(track.start_ns, 0)
        np.testing.assert_allclose(track.duration_ns, 100)
        envelopes = [track.envelopes[i] for i in track.envelope_index]
        assert len({envelope.identity for envelope in envelopes}) == 1
        np.testing.assert_array_equal(envelopes[0].sample_ns, np.linspace(0, 100, 33))
        np.testing.assert_allclose(
            envelopes[0].samples[[0, 16, 32]],
            [0.1353352832366127, 1, 0.1353352832366127],
        )
    np.testing.assert_allclose(
        f1.phase_rad[[0, 1, 23]], [0, 2.39996322, 4.933671602563308]
    )
    np.testing.assert_allclose(
        f2.phase_rad[[0, 1, 23]], [0, 3.51296322, 5.399930373844967]
    )


def test_dyson_ftf_phase_sweep_builds_short_resonant_plateaus() -> None:
    model, batch = _built_feature("feature_dyson_ftf_phase_sweep", (0, 0, 0))
    (track,) = batch.tracks
    assert track.port == "f1_charge"
    drive = next(drive for drive in model.drives if drive.name == track.port)
    element = _ground_transition_element_ghz(drive, 2)
    np.testing.assert_allclose(track.amplitude * element, 0.00015)
    gap_ghz = model.energies_ghz[2] - model.energies_ghz[0]
    np.testing.assert_allclose(track.frequency_ghz, gap_ghz, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(batch.points, np.arange(24))
    assert segment_spans(batch) == (((0, 8),),) * 24
    assert all(track.envelopes[i].kind == "constant" for i in track.envelope_index)
    np.testing.assert_allclose(
        track.phase_rad[[0, 1, 23]], [0, 2.39996322, 4.933671602563308]
    )


def test_multitone_rwa_integer_pair_builds_weak_long_plateaus() -> None:
    model, batch = _built_feature("feature_multitone_rwa_integer_long_pair")
    first, second = batch.tracks
    assert (first.port, second.port) == ("charge", "charge_2")
    assert segment_spans(batch) == (((0, 512),),)
    np.testing.assert_array_equal(batch.points, [0])
    gap_ghz = model.energies_ghz[1] - model.energies_ghz[0]
    for track, coupling_ghz, detuning_ghz in (
        (first, 0.00015, 0.0),
        (second, 0.000015, 0.050),
    ):
        drive = next(drive for drive in model.drives if drive.name == track.port)
        element = _ground_transition_element_ghz(drive, 1)
        np.testing.assert_allclose(track.amplitude * element, [coupling_ghz])
        np.testing.assert_allclose(
            track.frequency_ghz - gap_ghz, [detuning_ghz], atol=1e-12
        )
        np.testing.assert_array_equal(track.start_ns, [0])
        np.testing.assert_array_equal(track.duration_ns, [512])
        np.testing.assert_array_equal(track.phase_rad, [0])
        assert track.envelopes[track.envelope_index[0]].kind == "constant"


def test_dyson_ftf_detuned_plateau_builds_one_offset_f1_tone() -> None:
    model, batch = _built_feature("feature_dyson_ftf_detuned_plateau", (0, 0, 0))
    (track,) = batch.tracks
    assert track.port == "f1_charge"
    drive = next(drive for drive in model.drives if drive.name == track.port)
    element = _ground_transition_element_ghz(drive, 2)
    gap_ghz = model.energies_ghz[2] - model.energies_ghz[0]
    np.testing.assert_allclose(track.amplitude * element, [0.0005])
    np.testing.assert_allclose(track.frequency_ghz - gap_ghz, [-0.025], atol=1e-12)
    np.testing.assert_array_equal(track.phase_rad, [0])
    assert segment_spans(batch) == (((0, 32),),)
    assert track.envelopes[track.envelope_index[0]].kind == "constant"


def test_dyson_ftf_low_power_spectrum_builds_two_weak_f1_sweeps() -> None:
    model, batch = _built_feature("feature_dyson_ftf_low_power_spectrum", (0, 0, 0))
    (track,) = batch.tracks
    assert track.port == "f1_charge"
    drive = next(drive for drive in model.drives if drive.name == track.port)
    element = _ground_transition_element_ghz(drive, 2)
    gap_ghz = model.energies_ghz[2] - model.energies_ghz[0]
    np.testing.assert_allclose(
        track.amplitude * element, np.repeat([0.0000035, 0.000007], 101)
    )
    np.testing.assert_allclose(
        track.frequency_ghz - gap_ghz,
        np.tile(np.linspace(-0.00075, 0.00075, 101), 2),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_array_equal(batch.points, np.arange(202))
    np.testing.assert_array_equal(track.phase_rad, np.zeros(202))
    assert segment_spans(batch) == (((0, 1000),),) * 202
    assert all(track.envelopes[i].kind == "constant" for i in track.envelope_index)
