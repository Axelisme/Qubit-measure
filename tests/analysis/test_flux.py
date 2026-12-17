"""Public linear flux coordinates in native device units."""

import pytest
from zcu_tools.analysis import flux


def test_flux_adds_offset_and_signed_device_contributions() -> None:
    frame = flux.FluxFrame(
        offset=0.5,
        devices={
            "bias": flux.DevicePeriod(0.002, "A"),
            "coil": flux.DevicePeriod(-0.01, "A"),
        },
    )
    assert flux.flux_from_device_values(
        frame, {"bias": 0.001, "coil": 0.002}
    ) == pytest.approx(0.8)


@pytest.mark.parametrize("period", [0.002, -0.002])
def test_projection_inverts_forward_flux_with_other_devices_fixed(
    period: float,
) -> None:
    frame = flux.FluxFrame(
        0.5, {"bias": flux.DevicePeriod(period), "coil": flux.DevicePeriod(0.01)}
    )
    value = flux.device_value_at_flux(
        frame, {"coil": 0.002, "bias": float("nan")}, device_name="bias", flux=0.5
    )
    assert value == pytest.approx(-0.2 * period)
    assert flux.flux_from_device_values(
        frame, {"coil": 0.002, "bias": value}
    ) == pytest.approx(0.5)


def test_inverse_recovers_unwrapped_offset_and_ignores_missing_devices() -> None:
    devices = {
        "bias": flux.DevicePeriod(4),
        "coil": flux.DevicePeriod(-2),
        "absent": flux.DevicePeriod(1),
    }
    values = {"bias": -8.0, "coil": 0.5, "unused": float("nan")}
    offset = flux.offset_for_flux(devices, values, flux=0.5)
    assert offset == pytest.approx(2.75)
    assert flux.flux_from_device_values(
        flux.FluxFrame(offset, devices), values
    ) == pytest.approx(0.5)


@pytest.mark.parametrize("values", [{}, {"unused": float("nan")}])
def test_absent_devices_contribute_zero(values: dict[str, float]) -> None:
    frame = flux.FluxFrame(1.25, {"bias": flux.DevicePeriod(4)})
    assert flux.flux_from_device_values(frame, values) == 1.25
    assert flux.device_value_at_flux(frame, values, device_name="bias", flux=0.5) == -3
    assert flux.offset_for_flux(frame.devices, values, flux=0.5) == 0.5


@pytest.mark.parametrize(
    "bad", [True, float("nan"), float("inf"), -float("inf"), 1j, "1"]
)
def test_used_invalid_value_names_device_at_all_math_seams(bad: float) -> None:
    frame = flux.FluxFrame(
        0.5, {"bias": flux.DevicePeriod(4), "coil": flux.DevicePeriod(-2)}
    )
    with pytest.raises(ValueError, match="coil"):
        flux.flux_from_device_values(frame, {"coil": bad})
    with pytest.raises(ValueError, match="coil"):
        flux.device_value_at_flux(frame, {"coil": bad}, device_name="bias", flux=0.5)
    with pytest.raises(ValueError, match="coil"):
        flux.offset_for_flux(frame.devices, {"coil": bad}, flux=0.5)


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), 1j, "1"])
def test_offsets_and_targets_reject_invalid_numbers(bad: float) -> None:
    with pytest.raises(ValueError, match="offset"):
        flux.FluxFrame(bad, {})
    frame = flux.FluxFrame(0, {"bias": flux.DevicePeriod(1)})
    with pytest.raises(ValueError, match="flux"):
        flux.device_value_at_flux(frame, {}, device_name="bias", flux=bad)
    with pytest.raises(ValueError, match="flux"):
        flux.offset_for_flux(frame.devices, {}, flux=bad)


@pytest.mark.parametrize("bad", [0, True, float("nan"), float("inf"), 1j, "1"])
def test_period_rejects_zero_and_invalid_numbers(bad: float) -> None:
    with pytest.raises(ValueError, match="period"):
        flux.DevicePeriod(bad)


@pytest.mark.parametrize("name", ["bias.local", "", " \t "])
def test_math_rejects_invalid_device_names(name: str) -> None:
    with pytest.raises(ValueError, match="(?i)device name"):
        flux.FluxFrame(0, {name: flux.DevicePeriod(4)})
    frame = flux.FluxFrame(0, {"bias": flux.DevicePeriod(4)})
    with pytest.raises(ValueError, match="(?i)device name"):
        flux.device_value_at_flux(frame, {}, device_name=name, flux=0.5)


@pytest.mark.parametrize("name", [" Bias ", "bias", "BIAS", "偏壓", "bias．local"])
def test_math_preserves_valid_names_and_snapshots_periods(name: str) -> None:
    devices = {name: flux.DevicePeriod(4, "V")}
    frame = flux.FluxFrame(-0.25, devices)
    devices.clear()
    assert flux.flux_from_device_values(frame, {name: 3}) == 0.5
    assert flux.device_value_at_flux(frame, {}, device_name=name, flux=0.5) == 3


@pytest.mark.parametrize(
    ("actual", "expected", "matches"),
    [
        ("A", "A", True),
        (None, None, True),
        (None, "native", True),
        ("native", None, True),
        ("mA", "A", False),
        (None, "A", False),
        ("A", None, False),
        ("native", "V", False),
        ("a", "A", False),
        (" A ", "A", False),
    ],
)
def test_device_units_match_exactly_without_conversion(
    actual: str | None, expected: str | None, matches: bool
) -> None:
    if matches:
        assert flux.require_matching_device_unit("coil", actual, expected) is None
    else:
        with pytest.raises(ValueError, match="coil") as error:
            flux.require_matching_device_unit("coil", actual, expected)
        message = str(error.value)
        assert repr(actual if actual is not None else "native") in message
        assert repr(expected if expected is not None else "native") in message


@pytest.mark.parametrize("unknown", [None, "", " \t ", "native", "a.u."])
def test_unrecorded_device_unit_is_compatible_with_a_recorded_unit(
    unknown: str | None,
) -> None:
    flux.require_compatible_device_units("coil", "A", unknown)
    flux.require_compatible_device_units("coil", unknown, "A")


def test_incompatible_recorded_units_name_instrument_and_both_units() -> None:
    with pytest.raises(ValueError, match="coil.*'A'.*'V'"):
        flux.require_compatible_device_units("coil", "A", "V")


def test_joint_solve_reaches_unwrapped_targets_with_crosstalk() -> None:
    frames = {
        "F1": flux.FluxFrame(
            0.25,
            {
                "bias1": flux.DevicePeriod(2, "A"),
                "bias2": flux.DevicePeriod(8, "V"),
                "coil": flux.DevicePeriod(-4, "A"),
            },
        ),
        "F2": flux.FluxFrame(
            -0.5,
            {"bias2": flux.DevicePeriod(-4, "V"), "coil": flux.DevicePeriod(8, "A")},
        ),
        "coupler": flux.FluxFrame(
            0.125,
            {
                "bias1": flux.DevicePeriod(16, "A"),
                "bias2": flux.DevicePeriod(8, "V"),
                "coil": flux.DevicePeriod(2, "A"),
            },
        ),
    }
    targets = {"coupler": 1.625, "F1": 1.25, "F2": 0.375}

    values = flux.solve_device_values(
        frames, targets, device_names=("coil", "bias1", "bias2"), fixed_values={}
    )

    assert values.keys() == {"bias1", "bias2", "coil"}
    for name, frame in frames.items():
        assert flux.flux_from_device_values(frame, values) == pytest.approx(
            targets[name], abs=1e-12, rel=0
        )


@pytest.fixture
def coupled_bias_frame() -> flux.FluxFrame:
    return flux.FluxFrame(
        0.5, {"bias": flux.DevicePeriod(2, "A"), "coil": flux.DevicePeriod(-4, "A")}
    )


def test_joint_solve_accounts_for_fixed_device(
    coupled_bias_frame: flux.FluxFrame,
) -> None:
    target = -1.25
    fixed = {"coil": 2.0}
    values = flux.solve_device_values(
        {"F1": coupled_bias_frame},
        {"F1": target},
        device_names=("bias",),
        fixed_values=fixed,
    )

    assert values.keys() == {"bias"}
    assert flux.flux_from_device_values(
        coupled_bias_frame, {**fixed, **values}
    ) == pytest.approx(target, abs=1e-12, rel=0)


@pytest.mark.parametrize("device_names", [(), ("bias", "coil")])
def test_joint_solve_requires_as_many_devices_as_targets(
    coupled_bias_frame: flux.FluxFrame, device_names: tuple[str, ...]
) -> None:
    with pytest.raises(ValueError, match="one solve device per target component"):
        flux.solve_device_values(
            {"F1": coupled_bias_frame},
            {"F1": 0.5},
            device_names=device_names,
            fixed_values={},
        )


@pytest.mark.parametrize("second_period", [1.0, 1.0 + 1e-13])
def test_joint_solve_rejects_singular_and_nearly_singular_frames(
    second_period: float,
) -> None:
    frames = {
        "F1": flux.FluxFrame(
            0, {"bias": flux.DevicePeriod(1), "coil": flux.DevicePeriod(1)}
        ),
        "F2": flux.FluxFrame(
            0, {"bias": flux.DevicePeriod(1), "coil": flux.DevicePeriod(second_period)}
        ),
    }
    with pytest.raises(ValueError, match="singular or nearly singular"):
        flux.solve_device_values(
            frames,
            {"F1": 0.5, "F2": 0.5},
            device_names=("bias", "coil"),
            fixed_values={},
        )


def test_joint_solve_names_a_device_missing_its_fixed_value(
    coupled_bias_frame: flux.FluxFrame,
) -> None:
    with pytest.raises(ValueError, match="F1.*coil.*fixed value"):
        flux.solve_device_values(
            {"F1": coupled_bias_frame},
            {"F1": 0.5},
            device_names=("bias",),
            fixed_values={},
        )


@pytest.mark.parametrize(
    ("device_names", "fixed_values"),
    [(("bias", "coil"), {"trim": 0.0}), (("bias", "trim"), {"coil": 0.0})],
)
def test_joint_solve_requires_matching_units_for_each_shared_device(
    coupled_bias_frame: flux.FluxFrame,
    device_names: tuple[str, ...],
    fixed_values: dict[str, float],
) -> None:
    frames = {
        "F1": coupled_bias_frame,
        "F2": flux.FluxFrame(
            0, {"coil": flux.DevicePeriod(8, "mA"), "trim": flux.DevicePeriod(-2, "V")}
        ),
    }
    with pytest.raises(ValueError, match="coil.*'mA'.*'A'"):
        flux.solve_device_values(
            frames,
            {"F1": 0.5, "F2": 0.5},
            device_names=device_names,
            fixed_values=fixed_values,
        )


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), 1j, "0.5"])
@pytest.mark.parametrize("invalid_field", ["target", "fixed"])
def test_joint_solve_rejects_nonfinite_or_nonreal_values(
    coupled_bias_frame: flux.FluxFrame, invalid_field: str, bad: float
) -> None:
    target, fixed = (bad, 0.0) if invalid_field == "target" else (0.5, bad)
    field = "target flux for 'F1'" if invalid_field == "target" else "device 'coil'"
    with pytest.raises(ValueError, match=field + ".*finite"):
        flux.solve_device_values(
            {"F1": coupled_bias_frame},
            {"F1": target},
            device_names=("bias",),
            fixed_values={"coil": fixed},
        )


def test_joint_solve_requires_matching_component_names(
    coupled_bias_frame: flux.FluxFrame,
) -> None:
    with pytest.raises(ValueError, match="missing targets:.*F1.*missing frames:.*F2"):
        flux.solve_device_values(
            {"F1": coupled_bias_frame},
            {"F2": 0.5},
            device_names=("bias",),
            fixed_values={"coil": 0.0},
        )


def test_joint_solve_rejects_duplicate_device_names(
    coupled_bias_frame: flux.FluxFrame,
) -> None:
    frames = {"F1": coupled_bias_frame, "F2": coupled_bias_frame}
    with pytest.raises(ValueError, match="duplicate.*bias"):
        flux.solve_device_values(
            frames,
            {"F1": 0.5, "F2": 0.5},
            device_names=("bias", "bias"),
            fixed_values={"coil": 0.0},
        )


def test_joint_solve_with_no_targets_returns_no_device_values() -> None:
    assert flux.solve_device_values({}, {}, device_names=(), fixed_values={}) == {}


@pytest.mark.parametrize(
    ("offset", "period", "target", "field"),
    [
        (0.0, 1e-320, 0.5, "coefficients"),
        (-1e308, 1.0, 1e308, "remaining flux"),
        (0.0, 1e308, 2.0, "device 'bias' solution"),
    ],
)
def test_joint_solve_rejects_nonfinite_computed_values(
    offset: float, period: float, target: float, field: str
) -> None:
    frames = {"F1": flux.FluxFrame(offset, {"bias": flux.DevicePeriod(period)})}
    with pytest.raises(ValueError, match=field + ".*finite"):
        flux.solve_device_values(
            frames, {"F1": target}, device_names=("bias",), fixed_values={}
        )


@pytest.mark.parametrize(
    ("half", "expected"), [(-0.1, (-1.0, 0.4)), (0.5, (1.0, 0.0)), (0.0, (1.0, 0.5))]
)
def test_first_device_reduces_offset_and_uses_positive_at_endpoints(
    half: float, expected: tuple[float, float]
) -> None:
    result = flux.calibrate_device(
        {},
        {"local": float("nan")},
        device_name="local",
        half=half,
        period=-1,
        offset=None,
    )
    assert (result.period, result.offset) == pytest.approx(expected)
    assert result.compared_offsets is None


@pytest.mark.parametrize(
    ("half", "period", "endpoint"), [(0.035, 0.01, 0.0), (0.3, 0.1, 0.5)]
)
def test_first_device_uses_positive_direction_near_offset_endpoints(
    half: float, period: float, endpoint: float
) -> None:
    result = flux.calibrate_device(
        {}, {}, device_name="l", half=half, period=period, offset=None
    )
    assert result.period == period
    assert 0 <= result.offset <= 0.5
    assert result.offset == pytest.approx(endpoint)
    assert result.compared_offsets is None


@pytest.mark.parametrize(
    ("scan", "offset", "expected", "compared"),
    [
        ((-0.1, 2.0), 0.2, (-1.0, 0.2), (0.4, 0.2)),
        ((0.0, 0.0), 0.2, (1.0, 0.5), (0.5, 0.5)),
        ((0.1, 0.0), 0.5 - 1e-16, (1.0, 0.4), (0.4, 0.6)),
        ((-0.1, 2.0), 1.2, (-1.0, 1.2), (1.4, 1.2)),
        ((-0.1, 2.0), None, (1.0, 0.4), (0.4, 0.2)),
        ((-0.1, None), None, (1.0, 0.6), (0.6, 0.4)),
    ],
)
def test_new_device_compares_offset_branches_or_defaults_positive_without_offset(
    scan: tuple[float, float | None],
    offset: float | None,
    expected: tuple[float, float],
    compared: tuple[float, float],
) -> None:
    half, coil = scan
    result = flux.calibrate_device(
        {"coil": flux.DevicePeriod(10, "mA")},
        {} if coil is None else {"coil": coil},
        device_name="local",
        half=half,
        period=1,
        offset=offset,
    )
    assert (result.period, result.offset) == pytest.approx(expected)
    assert result.compared_offsets == pytest.approx(compared)


def test_recalibrating_local_after_a_flux_jump_preserves_direction() -> None:
    result = flux.calibrate_device(
        {"coil": flux.DevicePeriod(10, "mA"), "local": flux.DevicePeriod(-1, "V")},
        {"coil": 0},
        device_name="local",
        half=0.3,
        period=1,
        offset=0.2,
    )
    assert result.period == -1
    assert result.offset == pytest.approx(-0.2)
    assert result.compared_offsets is None


def test_recalibrating_coil_across_zero_offset_keeps_half_on_same_side() -> None:
    result = flux.calibrate_device(
        {"coil": flux.DevicePeriod(10, "mA")},
        {},
        device_name="coil",
        half=5.1,
        period=10,
        offset=0.01,
    )
    assert result.period == 10
    assert result.offset == pytest.approx(-0.01)
    assert result.compared_offsets is None
    frame = flux.FluxFrame(result.offset, {"coil": flux.DevicePeriod(result.period)})
    assert flux.device_value_at_flux(
        frame, {}, device_name="coil", flux=0.5
    ) == pytest.approx(5.1)


def test_only_scanned_period_without_offset_still_reduces_offset() -> None:
    result = flux.calibrate_device(
        {"local": flux.DevicePeriod(1)},
        {},
        device_name="local",
        half=-0.2,
        period=1,
        offset=None,
    )
    assert result.period == -1
    assert result.offset == pytest.approx(0.3)
    assert result.compared_offsets is None


def test_known_direction_without_offset_wraps_offset_modulo_one() -> None:
    result = flux.calibrate_device(
        {"local": flux.DevicePeriod(-2), "coil": flux.DevicePeriod(10)},
        {"coil": 2},
        device_name="local",
        half=-0.4,
        period=1,
        offset=None,
    )
    assert result.period == -1
    assert result.offset == pytest.approx(0.9)
    assert result.compared_offsets is None


@pytest.mark.parametrize("name", ["local.bias", " "])
def test_calibration_rejects_invalid_device_name(name: str) -> None:
    with pytest.raises(ValueError, match=repr(name).replace(".", r"\.")):
        flux.calibrate_device({}, {}, device_name=name, half=0, period=1, offset=None)


@pytest.mark.parametrize(
    ("half", "period", "offset"),
    [
        (float("nan"), 1, None),
        (0, 0, None),
        (0, float("inf"), None),
        (0, 1, float("inf")),
    ],
)
def test_invalid_scan_inputs_name_scanned_device(
    half: float, period: float, offset: float | None
) -> None:
    with pytest.raises(ValueError, match="local"):
        flux.calibrate_device(
            {}, {}, device_name="local", half=half, period=period, offset=offset
        )


def test_invalid_fixed_value_names_its_device() -> None:
    with pytest.raises(ValueError, match="coil"):
        flux.calibrate_device(
            {"coil": flux.DevicePeriod(10)},
            {"coil": float("inf")},
            device_name="local",
            half=0,
            period=1,
            offset=None,
        )


def test_sequential_device_calibrations_recover_the_relative_flux_direction() -> None:
    truth = flux.FluxFrame(
        0.65, {"local": flux.DevicePeriod(1, "V"), "coil": flux.DevicePeriod(-10, "mA")}
    )
    local_half = flux.device_value_at_flux(truth, {}, device_name="local", flux=0.5)
    local = flux.calibrate_device(
        {},
        {},
        device_name="local",
        half=local_half,
        period=1,
        offset=None,
    )
    fixed = {"local": 0.1}
    coil_half = flux.device_value_at_flux(truth, fixed, device_name="coil", flux=0.5)
    periods = {"local": flux.DevicePeriod(local.period, "V")}
    coil = flux.calibrate_device(
        periods,
        fixed,
        device_name="coil",
        half=coil_half,
        period=10,
        offset=local.offset,
    )
    recovered = flux.FluxFrame(
        coil.offset, {**periods, "coil": flux.DevicePeriod(coil.period, "mA")}
    )
    orientation = 1 if local.period > 0 else -1
    for values in ({}, {"local": 0.17}, {"coil": -3.0}, {"local": -0.31, "coil": 1.7}):
        expected = orientation * flux.flux_from_device_values(truth, values)
        difference = flux.flux_from_device_values(recovered, values) - expected
        assert difference == pytest.approx(round(difference))


def test_constant_frame_and_unknown_projection() -> None:
    frame = flux.FluxFrame(1.5, {})
    assert flux.flux_from_device_values(frame, {}) == 1.5
    assert flux.offset_for_flux({}, {}, flux=1.5) == 1.5
    with pytest.raises(ValueError, match="unknown.*bias"):
        flux.device_value_at_flux(frame, {}, device_name="bias", flux=0.5)
    with pytest.raises(ValueError, match="unit"):
        flux.DevicePeriod(4, " ")
