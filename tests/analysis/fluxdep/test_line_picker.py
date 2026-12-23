from __future__ import annotations

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from zcu_tools.analysis.fluxdep import (
    FluxPickInputs,
    FluxPickState,
    TwoLinePicker,
    find_common_mirror_position,
    fold_initial_lines,
    mirror_loss_at,
    move_line,
    swap_lines,
)
from zcu_tools.analysis.fluxdep.line_state import analyze_flux_pick


def _spectrum(n_dev: int = 60, n_freq: int = 30):
    devs = np.linspace(-5.0, 5.0, n_dev).astype(np.float64)
    freqs = np.linspace(4.0, 5.0, n_freq).astype(np.float64)
    sig = np.zeros((n_dev, n_freq), dtype=np.complex128)
    sig += np.exp(-(devs[:, None] ** 2) / (2 * 1.0**2))
    return sig, devs, freqs


def _make_picker(**kwargs) -> TwoLinePicker:
    sig, devs, freqs = _spectrum()
    fig = Figure()
    FigureCanvasAgg(fig)
    return TwoLinePicker(fig, sig, devs, freqs, **kwargs)


@pytest.mark.parametrize(
    ("half", "integer", "message"),
    [(float("nan"), 2.0, "flux_half"), (0.0, float("inf"), "flux_int")],
)
def test_flux_pick_state_rejects_nonfinite_positions(
    half: float, integer: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        FluxPickState(flux_half=half, flux_int=integer)


def test_flux_pick_inputs_own_read_only_data_with_axis_separation() -> None:
    signals, devs, freqs = _spectrum()
    expected = complex(signals[0, 0])

    inputs = FluxPickInputs(signals, devs, freqs)
    signals[0, 0] += 5.0

    assert inputs.signals[0, 0] == expected
    assert not inputs.signals.flags.writeable
    assert inputs.min_distance == pytest.approx(0.1)


def test_analyze_flux_pick_accepts_close_lines_without_mutation() -> None:
    signals, devs, freqs = _spectrum()
    inputs = FluxPickInputs(signals, devs, freqs)
    state = FluxPickState(
        flux_half=1.5, flux_int=1.4375, conjugate=True, magnitude_only=True
    )

    analysis = analyze_flux_pick(inputs, state)

    assert analysis.flux_half == 1.5
    assert analysis.flux_int == 1.4375
    assert analysis.flux_period == 0.125
    assert state == FluxPickState(
        flux_half=1.5, flux_int=1.4375, conjugate=True, magnitude_only=True
    )
    np.testing.assert_array_equal(inputs.signals, signals)
    np.testing.assert_array_equal(inputs.dev_values, devs)
    np.testing.assert_array_equal(inputs.freqs, freqs)


def test_analyze_flux_pick_rejects_coincident_lines() -> None:
    signals, devs, freqs = _spectrum()
    inputs = FluxPickInputs(signals, devs, freqs)
    state = FluxPickState(flux_half=0.0, flux_int=0.0)

    with pytest.raises(ValueError, match="separated"):
        analyze_flux_pick(inputs, state)
    np.testing.assert_array_equal(inputs.signals, signals)
    np.testing.assert_array_equal(inputs.dev_values, devs)
    np.testing.assert_array_equal(inputs.freqs, freqs)


def test_flux_pick_inputs_reject_mismatched_signal_shape() -> None:
    signals, devs, freqs = _spectrum()
    with pytest.raises(ValueError, match="signals shape"):
        FluxPickInputs(signals[:-1], devs, freqs)


def test_mirror_loss_at_uses_valid_rows_of_symmetric_spectrum() -> None:
    signals, devs, _freqs = _spectrum()
    real = np.abs(signals)

    loss, mean = mirror_loss_at(devs, real, 0.0)

    assert loss.shape == real.shape
    assert mean == pytest.approx(0.0, abs=1e-10)


def _phase_mirrored_spectrum() -> FluxPickInputs:
    """A strong phase mirrored about 0.4 with a weak dip mirrored about 0.6.

    The phase is flat along frequency, so the magnitude and the contrast along
    frequency show only the dip.
    """
    devs = np.linspace(-5.0, 5.0, 51)
    freqs = np.linspace(4.0, 5.0, 41)
    line = 4.2 + 0.03 * (devs[:, None] - 0.6) ** 2
    dip = 0.02 / (1 + ((freqs - line) / 0.05) ** 2)
    return FluxPickInputs(
        np.asarray(
            np.exp(0.2j * (devs[:, None] - 0.4) ** 2) * (1 - dip), np.complex128
        ),
        devs,
        freqs,
    )


@pytest.mark.parametrize("magnitude_only", [False, True])
def test_auto_align_compares_complex_iq_in_either_display(magnitude_only: bool) -> None:
    inputs = _phase_mirrored_spectrum()
    figure = Figure()
    FigureCanvasAgg(figure)
    picker = TwoLinePicker(
        figure,
        inputs.signals,
        inputs.dev_values,
        inputs.freqs,
        flux_half=0.6,
        flux_int=-4.0,
        force_magnitude=magnitude_only,
    )

    reasons = picker.auto_align()

    assert picker.flux_half == pytest.approx(0.4, abs=0.06)
    assert picker.flux_int == -4.0
    assert len(reasons) == 1
    assert "integer flux" in reasons[0]


def test_align_on_magnitude_changes_alignment_and_loss_but_not_the_spectrum() -> None:
    inputs = _phase_mirrored_spectrum()
    figure = Figure()
    FigureCanvasAgg(figure)
    picker = TwoLinePicker(
        figure,
        inputs.signals,
        inputs.dev_values,
        inputs.freqs,
        flux_half=0.5,
        flux_int=-4.0,
        onetone=True,
    )
    shown = figure.axes[0].get_images()[0].get_array()
    assert shown is not None
    before = shown.copy()

    picker.set_align_signal("magnitude")
    picker.auto_align()

    assert picker.align_signal == "magnitude"
    assert not picker.magnitude_only
    assert picker.flux_half == pytest.approx(0.6, abs=0.06)
    _, loss = mirror_loss_at(
        inputs.dev_values, np.abs(inputs.signals), picker.flux_half
    )
    assert figure.axes[1].get_title() == f"mirror loss: {loss:.4f}"
    after = figure.axes[0].get_images()[0].get_array()
    np.testing.assert_array_equal(after, before)
    picker.set_magnitude_only(on=True)
    assert picker.align_signal == "magnitude"


def test_swap_lines_preserves_settings_and_original_state() -> None:
    committed = FluxPickState(
        flux_half=1.0, flux_int=-2.0, conjugate=True, magnitude_only=True
    )

    candidate = swap_lines(committed)

    assert (candidate.flux_half, candidate.flux_int) == (-2.0, 1.0)
    assert candidate.conjugate and candidate.magnitude_only
    assert (committed.flux_half, committed.flux_int) == (1.0, -2.0)


def test_move_line_clamps_preview_without_mutating_committed_state() -> None:
    committed = FluxPickState(flux_half=0.0, flux_int=2.0)

    candidate = move_line(committed, "half", 1.95, min_distance=0.1)

    assert (candidate.flux_half, candidate.flux_int) == pytest.approx((1.9, 2.0))
    assert (committed.flux_half, committed.flux_int) == (0.0, 2.0)


def test_move_line_conjugate_preserves_separation() -> None:
    committed = FluxPickState(flux_half=0.0, flux_int=2.0, conjugate=True)

    candidate = move_line(committed, "integer", 3.0, min_distance=0.1)

    assert (candidate.flux_half, candidate.flux_int) == (1.0, 3.0)


@pytest.mark.parametrize(
    ("role", "position", "min_distance", "message"),
    [
        ("unknown", 1.0, 0.1, "role"),
        ("half", float("nan"), 0.1, "position"),
        ("half", 1.0, -0.1, "min_distance"),
    ],
)
def test_move_line_rejects_invalid_action(
    role: str, position: float, min_distance: float, message: str
) -> None:
    committed = FluxPickState(flux_half=0.0, flux_int=2.0)
    with pytest.raises(ValueError, match=message):
        # tolerated: Exercise invalid role validation without changing the parameterized inputs.
        move_line(committed, role, position, min_distance=min_distance)  # pyright: ignore[reportArgumentType]
    assert (committed.flux_half, committed.flux_int) == (0.0, 2.0)


def test_fold_initial_lines_defaults() -> None:
    _sig, devs, _freqs = _spectrum()
    half, integer = fold_initial_lines(devs, None, None)
    assert devs[0] <= half <= devs[-1]
    assert devs[0] <= integer <= devs[-1]


_MAP_NOISE = 0.02


def _dip_maps(
    devs: np.ndarray, center: float, *, seed: int = 0, depth: float = 0.5
) -> list[np.ndarray]:
    """Two noisy maps whose dips lie at different frequencies, mirrored at center."""
    rng = np.random.default_rng(seed)
    freqs = np.linspace(0.0, 100.0, 201)
    maps = []
    for offset, curvature in ((20.0, 3.0), (80.0, -2.0)):
        line = offset + curvature * (devs - center) ** 2
        dip = depth / (1 + ((freqs - line[:, None]) / 2.0) ** 2)
        maps.append(0.9 - dip + rng.normal(0, _MAP_NOISE, dip.shape))
    return maps


@pytest.mark.parametrize("descending", [False, True])
def test_common_mirror_position_finds_the_center_shared_by_every_map(
    descending: bool,
) -> None:
    devs = np.linspace(-5.0, 5.0, 101)
    if descending:
        devs = devs[::-1]

    pos = find_common_mirror_position(devs, _dip_maps(devs, 0.7), 0.5, 1.0)

    assert pos == pytest.approx(0.7, abs=0.05)


def test_common_mirror_position_compares_each_map_before_averaging() -> None:
    devs = np.linspace(-5.0, 5.0, 101)
    image, _ = _dip_maps(devs, 0.7)

    # The two maps add up to a constant, so averaging them first shows nothing.
    pos = find_common_mirror_position(devs, [image, 1 - image], 0.5, 1.0)

    assert pos == pytest.approx(0.7, abs=0.05)


@pytest.mark.parametrize("edge", [-1, 1])
def test_common_mirror_position_is_not_pulled_to_the_scan_edge(edge: int) -> None:
    # A sloped line and a drifting level differ less between closer rows.
    devs = np.linspace(-8.0, 100.0, 109) * edge
    freqs = np.linspace(0.0, 100.0, 201)
    maps = []
    for image in _dip_maps(devs / 10, 0.0):
        sloped = 0.5 / (1 + ((freqs - 50 - 0.3 * devs[:, None]) / 2.0) ** 2)
        maps.append(image - sloped + 0.002 * devs[:, None])

    assert find_common_mirror_position(devs, maps, 0.0, 10.0) == pytest.approx(
        0.0, abs=0.5
    )


def test_common_mirror_position_ignores_unmeasured_rows() -> None:
    devs = np.linspace(-5.0, 5.0, 101)
    maps = _dip_maps(devs, 0.0)
    for image in maps:
        image[devs > 1.05] = np.nan

    assert find_common_mirror_position(devs, maps, 0.2, 1.0) == pytest.approx(
        0.0, abs=0.05
    )


def test_common_mirror_position_needs_shared_pixels_in_mirrored_rows() -> None:
    devs = np.linspace(-5.0, 5.0, 101)
    maps = _dip_maps(devs, 0.0)
    # Odd and even rows never measured the same pixel, so half the positions compare nothing.
    for image in maps:
        image[::2, ::2] = np.nan
        image[1::2, 1::2] = np.nan

    assert find_common_mirror_position(devs, maps, 0.2, 1.0) == pytest.approx(
        0.0, abs=0.05
    )


@pytest.mark.parametrize("last_measured", [-1.0, 0.0, 0.1])
def test_common_mirror_position_needs_rows_on_both_sides(last_measured: float) -> None:
    devs = np.linspace(-5.0, 5.0, 101)
    maps = _dip_maps(devs, 0.0)
    for image in maps:
        image[devs > last_measured + 0.05] = np.nan

    assert find_common_mirror_position(devs, maps, 0.0, 1.0) is None


def test_common_mirror_position_does_not_match_the_scan_edge_with_itself() -> None:
    devs = np.linspace(0.0, 10.0, 101)

    assert find_common_mirror_position(devs, _dip_maps(devs, 0.0), 0.0, 1.0) is None


def test_common_mirror_position_rejects_a_center_outside_the_search() -> None:
    devs = np.linspace(-5.0, 5.0, 101)

    assert find_common_mirror_position(devs, _dip_maps(devs, 2.0), 0.5, 1.0) is None


@pytest.mark.parametrize("seed", range(5))
def test_common_mirror_position_rejects_maps_without_lines(seed: int) -> None:
    devs = np.linspace(-5.0, 5.0, 101)
    noise = _dip_maps(devs, 0.0, seed=seed, depth=0.0)
    constant = [np.full_like(image, 0.9) for image in noise]

    assert find_common_mirror_position(devs, noise, 0.0, 1.0) is None
    assert find_common_mirror_position(devs, constant, 0.0, 1.0) is None


def test_common_mirror_position_ignores_a_constant_map() -> None:
    devs = np.linspace(-5.0, 5.0, 101)
    maps = [*_dip_maps(devs, 0.7), np.ones((101, 201))]

    assert find_common_mirror_position(devs, maps, 0.5, 1.0) == pytest.approx(
        0.7, abs=0.05
    )


def test_common_mirror_position_rejects_uneven_device_values() -> None:
    devs = np.linspace(-5.0, 5.0, 101)
    maps = _dip_maps(devs, 0.0)

    with pytest.raises(ValueError, match="evenly spaced"):
        find_common_mirror_position(devs**3, maps, 0.0, 1.0)


@pytest.mark.parametrize("biases", [1, 20])
def test_common_mirror_position_needs_a_scan(biases: int) -> None:
    fixed = np.ones(biases)

    assert find_common_mirror_position(fixed, [np.ones((biases, 5))], 1.0, 1.0) is None


def test_picker_drag_and_swap() -> None:
    picker = _make_picker()
    half0, int0 = picker.positions()
    picker.on_press(half0)
    picker.on_move(half0 + 0.5)
    half1, int1 = picker.positions()
    assert half1 != half0
    assert int1 == int0

    picker.swap()
    assert picker.positions() == (int1, half1)


def test_picker_magnitude_toggle() -> None:
    picker = _make_picker()
    assert picker.magnitude_only is False
    picker.set_magnitude_only(on=True)
    assert picker.magnitude_only is True


def test_picker_explicit_pick_hooks() -> None:
    picker = _make_picker()
    assert picker.selected_role is None
    picker.pick_half()
    assert picker.selected_role == "half"
    picker.pick_integer()
    assert picker.selected_role == "integer"
    picker.clear_selection()
    assert picker.selected_role is None


def test_picker_identifies_main_axes() -> None:
    signals, devs, freqs = _spectrum()
    figure = Figure()
    FigureCanvasAgg(figure)
    picker = TwoLinePicker(figure, signals, devs, freqs)
    main_axes, loss_axes = figure.axes

    assert picker.is_main_axes(main_axes)
    assert not picker.is_main_axes(loss_axes)
    assert not picker.is_main_axes(None)
