"""Explicit native selection, orientation and frequency conversion contracts."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep import native, project_native_spectrum
from zcu_tools.datafile import Container, ContainerAttrs, DataArray, LabberData


@pytest.fixture
def native_container():
    signals = np.array([[1j, 2j], [3j, 4j], [5j, 6j]])
    variable = DataArray(signals, ("frequency", "bias"), "a.u.")
    return Container(
        vars={
            "frequency": DataArray([4e9, 5e9, 6e9], unit="Hz"),
            "bias": DataArray([0.001, 0.002], unit="A"),
            "chosen": variable,
            "also_complex": variable,
        },
        docs={},
        groups={},
        attrs=ContainerAttrs("4.0", "test", None, {}),
    )


@pytest.mark.parametrize(
    "unit, scale", [("Hz", 1e9), ("kHz", 1e6), ("MHz", 1e3), ("GHz", 1.0)]
)
@pytest.mark.parametrize("device_first", [True, False])
def test_explicit_projection_handles_multiple_variables_and_axis_order(
    native_container, unit, scale, device_first
):
    variable = native_container.vars["chosen"]
    native_container = replace(
        native_container,
        vars={
            **native_container.vars,
            "frequency": DataArray(np.array([4.0, 5.0, 6.0]) * scale, unit=unit),
            "chosen": DataArray(
                variable.values.T if device_first else variable.values,
                ("bias", "frequency") if device_first else ("frequency", "bias"),
                "a.u.",
            ),
        },
    )
    result = project_native_spectrum(
        native_container, variable="chosen", device_axis="bias"
    )
    assert result.unit == "A"
    np.testing.assert_array_equal(result.dev_values, [0.001, 0.002])
    np.testing.assert_array_equal(result.freqs_mhz, [4000, 5000, 6000])
    np.testing.assert_array_equal(result.signals, [[1j, 3j, 5j], [2j, 4j, 6j]])


@pytest.mark.parametrize(
    "invalid",
    [
        "complex_device",
        "complex_frequency",
        "zero_imaginary",
        "short_axis",
        "wrong_dimension",
        "missing_coordinate",
        "repeated_dimension",
        "matrix_axis",
    ],
)
def test_projection_rejects_nonreal_or_mismatched_axes_with_candidates(
    native_container, invalid
):
    arrays = dict(native_container.vars)
    if invalid in ("complex_device", "zero_imaginary"):
        arrays["bias"] = DataArray(
            np.array([0.001, 0.002], dtype=complex)
            + (1j if invalid == "complex_device" else 0j),
            unit="A",
        )
    elif invalid == "complex_frequency":
        arrays["frequency"] = DataArray(np.array([4e9, 5e9, 6e9]) + 1j, unit="Hz")
    elif invalid == "short_axis":
        arrays["bias"] = DataArray([0.001], unit="A")
    elif invalid == "wrong_dimension":
        arrays["bias"] = DataArray([0.001, 0.002], ("other",), unit="A")
    elif invalid == "missing_coordinate":
        del arrays["bias"]
    elif invalid == "repeated_dimension":
        arrays["chosen"] = DataArray(np.eye(2, dtype=complex), ("bias", "bias"))
    else:
        arrays["bias"] = DataArray(np.array([[0.001, 0.002]]), ("x", "y"), unit="A")
    source = replace(native_container, vars=arrays)
    with pytest.raises(ValueError, match="available variables/axes") as caught:
        project_native_spectrum(source, variable="chosen", device_axis="bias")
    for candidate in ("chosen", "also_complex", "frequency [Hz]", "bias"):
        assert candidate in str(caught.value)


def test_projection_rejects_an_empty_axis(native_container):
    arrays = {
        "frequency": native_container.vars["frequency"],
        "bias": DataArray(np.array([]), unit="A"),
        "chosen": DataArray(
            np.empty((3, 0), dtype=complex), ("frequency", "bias"), "a.u."
        ),
    }
    source = replace(native_container, vars=arrays)
    with pytest.raises(ValueError, match="empty axis"):
        project_native_spectrum(source, variable="chosen", device_axis="bias")


@pytest.mark.parametrize("invalid", ["variable", "axis", "real", "1d", "unit"])
def test_invalid_projection_lists_all_variables_and_axis_units(
    native_container, invalid
):
    arrays = dict(native_container.vars)
    if invalid == "real":
        chosen = arrays["chosen"]
        arrays["chosen"] = replace(chosen, values=chosen.values.real)
    elif invalid == "1d":
        arrays["chosen"] = DataArray([1j, 2j], ("bias",), "a.u.")
    elif invalid == "unit":
        arrays["frequency"] = replace(arrays["frequency"], unit="hz")
    source = replace(native_container, vars=arrays)
    with pytest.raises(ValueError, match="available variables/axes") as caught:
        project_native_spectrum(
            source,
            variable="missing" if invalid == "variable" else "chosen",
            device_axis="missing" if invalid == "axis" else "bias",
        )
    message = str(caught.value)
    freq_label = "frequency [hz]" if invalid == "unit" else "frequency [Hz]"
    for candidate in ("chosen", "also_complex", freq_label, "bias [A]"):
        assert candidate in message


def test_labber_projection_returns_device_major_signals_and_mhz():
    data = LabberData(
        ("signal", "a.u.", np.array([[1j, 2j], [3j, 4j], [5j, 6j]])),
        [
            ("bias", "A", np.array([0.002, 0.001])),
            ("frequency", "Hz", np.array([6e9, 4.125e9, 5e9])),
        ],
    )

    result = native.project_labber_spectrum(data)

    assert result.unit == "native"
    np.testing.assert_array_equal(result.dev_values, [0.002, 0.001])
    np.testing.assert_array_equal(result.freqs_mhz, [6000, 4125, 5000])
    np.testing.assert_array_equal(result.signals, [[1j, 3j, 5j], [2j, 4j, 6j]])


def test_labber_projection_transposes_legacy_axis_order():
    data = LabberData(
        ("signal", "a.u.", np.array([[1j, 3j, 5j], [2j, 4j, 6j]])),
        [
            ("frequency", "Hz", np.array([4.125e9, 5e9, 6e9])),
            ("bias", "A", np.array([0.001, 0.002])),
        ],
    )

    result = native.project_labber_spectrum(data, transpose=True)

    np.testing.assert_array_equal(result.dev_values, [0.001, 0.002])
    np.testing.assert_array_equal(result.freqs_mhz, [4125, 5000, 6000])
    np.testing.assert_array_equal(result.signals, [[1j, 3j, 5j], [2j, 4j, 6j]])


@pytest.mark.parametrize(
    ("shape", "transpose"),
    [((2, 3, 2), False), ((2, 3), False), ((3, 2), True)],
)
def test_labber_projection_rejects_shapes_that_do_not_match_axes(
    shape: tuple[int, ...], transpose: bool
) -> None:
    device = ("bias", "A", np.array([0.002, 0.001]))
    frequency = ("frequency", "Hz", np.array([6e9, 4.125e9, 5e9]))
    data = LabberData(
        ("signal", "a.u.", np.zeros(shape, dtype=np.complex128)),
        [frequency, device] if transpose else [device, frequency],
    )

    with pytest.raises(ValueError, match="Labber z shape") as caught:
        native.project_labber_spectrum(data, transpose=transpose)

    message = str(caught.value)
    assert f"shape {shape}" in message
    assert "device axis length 2" in message
    assert "frequency axis length 3" in message


@pytest.mark.parametrize("axis_names", [[], ["bias"]])
def test_labber_projection_reports_axes_when_frequency_is_missing(axis_names):
    data = LabberData(
        ("signal", "a.u.", np.array([1j, 2j])),
        [(name, "A", np.array([0.001, 0.002])) for name in axis_names],
    )

    with pytest.raises(ValueError, match="axes") as caught:
        native.project_labber_spectrum(data)

    for name in axis_names:
        assert name in str(caught.value)
