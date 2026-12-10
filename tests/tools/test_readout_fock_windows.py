"""Analytic ladder checks with synthetic inputs, not circuit defaults."""

import json
from dataclasses import replace
from inspect import signature
from itertools import pairwise
from math import sqrt
from types import SimpleNamespace

import numpy as np
import pytest

from tools import _readout_fock_sweep
from tools._readout_fock_branch import FockLadders, dressed_ladders
from tools._readout_fock_inputs import Cavity, NumericCase
from tools._readout_fock_sweep import SweepGrid, sweep_cavity
from tools.readout_fock_limits import main


def test_windowed_ladders_keep_absolute_photon_labels_and_matrix_elements():
    # A diagonal charge term displaces the oscillator. Away from the cutoff,
    # E(n) = E_parent + n*f - g**2/f and |<n|a|n+1>| = sqrt(n+1).
    energies = np.array([0.0, 2.3, 4.7, 8.1])
    coupling = np.diag(np.array([0, 0.025, 0, 0], dtype=np.complex128))

    assert "window_photons" in signature(dressed_ladders).parameters, (
        "dressed ladders cannot yet use overlapping photon windows"
    )
    ladders = dressed_ladders(energies, coupling, 1.0, 32, window_photons=12)

    assert ladders.energies_ghz[1, 17:19] == pytest.approx(
        [19.299375, 20.299375], abs=1e-8
    )
    assert ladders.transitions[1, 17:19] == pytest.approx([sqrt(18), sqrt(19)])
    assert 0.97 < ladders.overlap[1, 17] < 0.99


def test_partial_photon_span_matches_whole_windowed_ladder():
    energies = np.array([0.0, 2.3, 4.7, 8.1])
    coupling = np.diag(np.array([0, 0.025, 0, 0], dtype=np.complex128))
    whole = dressed_ladders(energies, coupling, 1.0, 32, window_photons=12)

    segment = dressed_ladders(
        energies, coupling, 1.0, 32, window_photons=12, photon_span=(9, 21)
    )

    np.testing.assert_allclose(segment.energies_ghz, whole.energies_ghz[:, 9:21])
    np.testing.assert_allclose(segment.overlap, whole.overlap[:, 9:21])
    np.testing.assert_allclose(segment.transitions, whole.transitions[:, 9:21])


def test_interior_window_ladders_are_identical_after_cutoff_doubling():
    energies = np.array([0.0, 2.3, 4.7, 8.1])
    coupling = np.diag(np.array([0, 0.025, 0, 0], dtype=np.complex128))
    span = (37, 67)
    small = dressed_ladders(
        energies, coupling, 1.0, 96, window_photons=32, photon_span=span
    )
    big = dressed_ladders(
        energies, coupling, 1.0, 192, window_photons=32, photon_span=span
    )

    np.testing.assert_array_equal(small.energies_ghz, big.energies_ghz)
    np.testing.assert_array_equal(small.overlap, big.overlap)
    np.testing.assert_array_equal(small.transitions, big.transitions)


@pytest.fixture
def levels_with_fixed_pulls(monkeypatch):
    # The 0/1 and 1/2 couplings give n_crit = 100, 25, 25.
    case = NumericCase(
        Cavity(1.0, 2 * np.pi * 0.002, 0.0),
        np.array([0.0, 2.0, 4.0]),
        np.array([[0, 1, 0], [1, 0, 2], [0, 2, 0]], dtype=complex),
        0.05,
        3,
        np.array([1.0, 1.002, 1.0]),
    )

    def set_pulls(errors_by_window, *, critical_scale=1, ground_pull_profile=None):
        scaled = replace(case, coupling_ghz=case.coupling_ghz / sqrt(critical_scale))
        monkeypatch.setattr(
            _readout_fock_sweep,
            "load_case",
            lambda *_: SimpleNamespace(numeric=lambda: scaled),
        )

        def fixed_pull_ladders(
            _energies, _coupling, _bare, cutoff, *, photon_span, window_photons
        ):
            first, last = photon_span or (0, cutoff)
            errors = np.array(errors_by_window.get(window_photons, [0.005] * 3))
            frequencies = case.dispersive_ghz + errors * 0.002
            energies = frequencies[:, None] * np.arange(first, last)
            if ground_pull_profile is not None:
                energies[0, 1:] += 0.002 * np.cumsum(
                    ground_pull_profile(np.arange(first, last - 1))
                )
            return FockLadders(
                energies, np.ones_like(energies), np.ones((3, last - first - 1))
            )

        monkeypatch.setattr(_readout_fock_sweep, "dressed_ladders", fixed_pull_ladders)

    set_pulls({})
    return set_pulls


def test_windowed_sweep_rejects_a_cutoff_clipping_widened_windows(
    levels_with_fixed_pulls, tmp_path
):
    # For cap=50 the requested photon span ends at 112. The W32
    # outgoing assignment still needs the upper halo through 120.
    with pytest.raises(ValueError, match="cutoff.*window"):
        sweep_cavity(
            tmp_path, "six", "Q1", levels=(0,), grid=SweepGrid(119, 36, 16, 0.5)
        )


def test_windowed_scan_certifies_cutoff_without_solving_the_doubled_cutoff(
    levels_with_fixed_pulls, tmp_path
):
    result = sweep_cavity(
        tmp_path, "six", "Q1", levels=(0,), grid=SweepGrid(160, 36, 16, 0.5)
    )
    (cell,) = json.loads(json.dumps(result))["cells"]

    assert [scan["cutoff"] for scan in cell["scans"]] == [160, 160]
    assert cell["comparison"]["converged"]
    assert cell["comparison"]["max_shift_over_kappa"] == 0


def test_cavity_calibrates_each_level_to_its_own_critical_number(
    levels_with_fixed_pulls, tmp_path, capsys
):
    levels_with_fixed_pulls({16: [0.06, 0.01, 0.02], 32: [0.06, 0.01, 0.02]})

    assert (
        main([str(tmp_path), "six", "Q1", "--cutoff", "208", "--window-photons", "16"])
        == 0
    )
    ground, first, second = json.loads(capsys.readouterr().out)["cells"]

    assert ground["scans"][-1]["crossing"] is not None
    assert not ground["scans"][-1]["reached_cap"]
    for cell in (first, second):
        for scan in cell["scans"]:
            assert scan["samples"][-1]["deviation"]["photons"] == pytest.approx(25)
            assert scan["crossing"] is None
            assert scan["reached_cap"]
        for check in (cell["comparison"], cell["window_comparison"]):
            assert check["converged"]
            assert check["ratio"] == 1.0


@pytest.mark.parametrize(
    ("small_error", "large_error", "accepted"),
    [(-0.0097, 0.0100, True), (0.02, 0.04, False)],
    ids=["leaves-headroom", "uses-up-headroom"],
)
def test_unfailed_window_doubling_needs_headroom_in_linewidths(
    levels_with_fixed_pulls, tmp_path, small_error, large_error, accepted
):
    levels_with_fixed_pulls({16: [small_error, 0, 0], 32: [large_error, 0, 0]})

    result = sweep_cavity(
        tmp_path, "six", "Q1", levels=(0,), grid=SweepGrid(128, 36, 16, 0.5)
    )
    (cell,) = json.loads(json.dumps(result))["cells"]

    assert all(s["reached_cap"] and s["crossing"] is None for s in cell["scans"])
    assert cell["comparison"]["converged"]
    assert cell["window_comparison"]["converged"] is accepted
    assert cell["window_comparison"]["lower_bound"]
    assert cell["window_comparison"]["ratio"] == 0.5


def test_widened_scan_can_sample_without_changing_the_pull_or_cap(
    levels_with_fixed_pulls, tmp_path
):
    levels_with_fixed_pulls({16: [0.015, 0, 0], 32: [0.02, 0, 0]}, critical_scale=400)
    result = sweep_cavity(
        tmp_path,
        "six",
        "Q1",
        levels=(0,),
        grid=SweepGrid(43000, 36, 16, start_photons=10000),
    )
    payload = json.loads(json.dumps(result))
    (cell,) = payload["cells"]
    base, wide = cell["scans"]

    assert len(wide["samples"]) < len(base["samples"])
    assert wide["samples"][-1]["deviation"]["photons"] == pytest.approx(40000)
    assert max(p["poisson_tail"] for p in wide["samples"]) <= 1e-6
    assert cell["window_comparison"]["converged"]
    assert cell["window_comparison"]["max_shift_over_kappa"] == pytest.approx(0.005)
    assert cell["window_comparison"]["peak_error_over_kappa"] == pytest.approx(0.02)
    assert (
        payload["window_sampling"]["solved_blocks"]
        < payload["window_sampling"]["full_blocks"]
    )


def test_narrow_window_resolves_poisson_scale_and_preserves_log_landmarks(
    levels_with_fixed_pulls, tmp_path
):
    levels_with_fixed_pulls({}, critical_scale=20)
    result = sweep_cavity(
        tmp_path,
        "six",
        "Q1",
        levels=(0,),
        grid=SweepGrid(1400, 36, 16, start_photons=90, stop_photons=1010),
    )
    (cell,) = json.loads(json.dumps(result))["cells"]
    base, wide = cell["scans"]
    means = [p["deviation"]["photons"] for p in base["samples"]]

    assert all(b - a <= sqrt(a) / 2 for a, b in pairwise(means))
    log_means = [p["photons"] for p in cell["log_samples"]]
    assert log_means == [90, *(10 ** (i / 36) for i in range(71, 109)), 1010]
    assert set(log_means) <= set(means)
    assert {p["deviation"]["photons"] for p in wide["samples"]} <= set(log_means)


def test_widened_scan_checks_the_resolved_crossing_bracket(
    levels_with_fixed_pulls, tmp_path
):
    # A linear photon-resolved pull has the same dependence on the Poisson mean.
    levels_with_fixed_pulls(
        {16: [0, 0, 0], 32: [0, 0, 0]},
        critical_scale=10,
        ground_pull_profile=lambda n: 0.05 + 0.0002 * (n - 510),
    )
    result = sweep_cavity(
        tmp_path,
        "six",
        "Q1",
        levels=(0,),
        grid=SweepGrid(800, 36, 16, start_photons=480, stop_photons=540),
    )
    (cell,) = json.loads(json.dumps(result))["cells"]
    base, wide = cell["scans"]
    log_low = cell["log_samples"][-2]["photons"]
    low = base["crossing"]["bracket_low_photons"]
    high = base["samples"][-1]["deviation"]["photons"]

    assert log_low < low < 510 < high < cell["log_samples"][-1]["photons"]
    assert base["crossing"]["photons"] == pytest.approx(510)
    assert wide["crossing"]["bracket_low_photons"] == low
    assert wide["samples"][-1]["deviation"]["photons"] == high
    assert cell["window_comparison"]["converged"]


def test_unfailed_segment_counts_peaks_between_wide_samples(
    levels_with_fixed_pulls, tmp_path
):
    # The Poisson mean of (n - 510)^2 - n is (nbar - 510)^2.
    levels_with_fixed_pulls(
        {16: [0, 0, 0], 32: [0, 0, 0]},
        critical_scale=5.4,
        ground_pull_profile=lambda n: 0.049 - 0.00004 * ((n - 510) ** 2 - n),
    )
    result = sweep_cavity(
        tmp_path,
        "six",
        "Q1",
        levels=(0,),
        grid=SweepGrid(800, 36, 16, start_photons=480),
    )
    (cell,) = json.loads(json.dumps(result))["cells"]
    base, wide = cell["scans"]
    base_peak, wide_peak = (
        max(abs(p["deviation"]["pull"]) for p in s["samples"]) for s in (base, wide)
    )

    assert wide_peak < 0.048 < base_peak < 0.05
    assert cell["window_comparison"]["peak_error_over_kappa"] == base_peak
    assert cell["window_comparison"]["converged"]
    assert cell["window_comparison"]["ratio"] == 1


def test_censored_sweep_samples_the_exact_cap_above_a_log_grid_point(
    levels_with_fixed_pulls, tmp_path
):
    # The level's n_crit is 100 (to floating-point precision). This cap sits
    # just above the 10-photon log-grid point, even though log10 rounds to 1.
    exact_cap = 10.000000000000002
    result = sweep_cavity(
        tmp_path,
        "six",
        "Q1",
        levels=(0,),
        grid=SweepGrid(100, 36, ratio_cap=0.10000000000000002),
    )
    (cell,) = json.loads(json.dumps(result))["cells"]

    for scan in cell["scans"]:
        assert scan["samples"][-1]["deviation"]["photons"] == exact_cap
        assert scan["reached_cap"]
    assert cell["comparison"]["converged"]
    assert cell["comparison"]["lower_bound"]


def test_windowed_segment_resumes_each_level_at_its_own_ratio(
    levels_with_fixed_pulls, tmp_path, capsys
):
    exit_code = main(
        [
            str(tmp_path),
            "six",
            "Q1",
            "--levels",
            "0",
            "1",
            "--cutoff",
            "128",
            "--window-photons",
            "16",
            "--start-ratio",
            "0.25",
            "--ratio-cap",
            "0.5",
        ]
    )
    assert exit_code == 0
    cells = json.loads(capsys.readouterr().out)["cells"]
    endpoints = {}
    for cell in cells:
        points = cell["scans"][-1]["samples"]
        endpoints[cell["level"]] = tuple(
            p["deviation"]["photons"] for p in (points[0], points[-1])
        )
        assert cell["comparison"]["converged"]
    assert endpoints[0] == pytest.approx((25, 50))
    assert endpoints[1] == pytest.approx((6.25, 12.5))


def test_shared_absolute_segment_trims_each_level_to_its_own_cap(
    levels_with_fixed_pulls, tmp_path, capsys
):
    assert (
        main(
            [
                str(tmp_path),
                "six",
                "Q1",
                "--levels",
                "0",
                "1",
                "--cutoff",
                "128",
                "--window-photons",
                "16",
                "--start-photons",
                "20",
                "--stop-photons",
                "40",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)

    for cell, cap, ratio in zip(payload["cells"], (40, 25), (0.4, 1.0), strict=True):
        for scan in cell["scans"]:
            assert scan["samples"][0]["deviation"]["photons"] == 20
            assert scan["samples"][-1]["deviation"]["photons"] == pytest.approx(cap)
            assert scan["reached_cap"]
        assert cell["window_comparison"]["ratio"] == pytest.approx(ratio)


def test_single_level_segment_uses_absolute_photons_and_includes_both_ends(
    monkeypatch, tmp_path
):
    # E1−E0=2.3 GHz, f_r=1 GHz, and g01=0.02 GHz give n_crit,0=1056.25.
    case = NumericCase(
        Cavity(1.0, 2 * np.pi, 0.0),
        np.array([0.0, 2.3, 4.7, 8.1]),
        np.array(
            [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex
        ),
        0.02,
        3,
        np.array([1.0, 1.0, 1.0]),
    )
    monkeypatch.setattr(
        _readout_fock_sweep,
        "load_case",
        lambda *_: SimpleNamespace(numeric=lambda: case),
    )
    exact_cap = 316.875

    def curve(grid):
        result = sweep_cavity(tmp_path, "six", "Q1", levels=(0,), grid=grid)
        return json.loads(json.dumps(result))["cells"][0]["scans"][-1]["samples"]

    whole = curve(SweepGrid(480, 36, 16, 0.30, window_sample_every=1))
    part = curve(
        SweepGrid(480, 36, 16, 0.30, start_photons=280.0, window_sample_every=1)
    )

    assert part[0]["deviation"]["photons"] == 280.0
    assert part[-1]["deviation"]["photons"] == pytest.approx(exact_cap)
    expected = {
        row["deviation"]["photons"]: row["fock_pull_ghz"]
        for row in whole
        if row["deviation"]["photons"] > 280
    }
    actual = {row["deviation"]["photons"]: row["fock_pull_ghz"] for row in part[1:]}
    assert actual == pytest.approx(expected, abs=1e-10)
