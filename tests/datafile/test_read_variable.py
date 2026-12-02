"""Selected native numeric data can be read independently of other content."""

import errno
from pathlib import Path

import h5py as h5
import numpy as np
import pytest
from zcu_tools import datafile


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "one.h5"
    signal = datafile.Variable(
        np.array([1 + 2j, 3 - 4j]),
        (datafile.Axis("Frequency", "Hz", np.array([4e9, 5e9])),),
        "V",
    )
    datafile.save(
        path,
        datafile.Container(
            {"iq": signal}, {}, {}, datafile.ContainerAttrs("3.9", "tests", None, {})
        ),
    )
    return path


def test_returns_detached_coordinates_and_values_despite_unselected_damage(
    source: Path,
) -> None:
    with h5.File(source, "r+") as file:
        file.create_group("vars/broken")
        file.create_dataset("docs/cfg", data="not JSON")
        del file["groups"]
    with pytest.raises(datafile.FormatError):
        datafile.load(source)

    variable = datafile.read_variable(source, "iq")
    source.unlink()

    assert variable.unit == "V"
    np.testing.assert_array_equal(variable.values, [1 + 2j, 3 - 4j], strict=True)
    (axis,) = variable.axes
    assert (axis.name, axis.unit) == ("Frequency", "Hz")
    np.testing.assert_array_equal(axis.values, [4e9, 5e9], strict=True)


def test_missing_variable_reports_name_and_path(source: Path) -> None:
    with pytest.raises(KeyError, match="absent") as caught:
        datafile.read_variable(source, "absent")
    assert str(source) in str(caught.value)


@pytest.mark.parametrize("name", ["", ".", "..", "iq/values", "a\0b"])
def test_rejects_nonsegment_names_without_io(source: Path, name: str) -> None:
    with pytest.raises(ValueError, match="name"):
        datafile.read_variable(source.with_name("absent.h5"), name)


@pytest.mark.parametrize(
    "defect", ["version", "ancestor", "axis", "null_values", "external", "dangling"]
)
def test_malformed_selected_content_reports_format_error(
    source: Path, defect: str
) -> None:
    with h5.File(source, "r+") as file:
        if defect == "version":
            file.attrs["format_version"] = "4.0"
        elif defect == "ancestor":
            del file["vars"]
            file.create_dataset("vars", data=1)
        elif defect == "axis":
            axis = file["vars/iq/axes/Frequency"]
            del axis.attrs["unit"]
        elif defect == "null_values":
            del file["vars/iq/values"]
            file.create_dataset("vars/iq/values", data=h5.Empty("f8"))
        else:
            del file["vars/iq"]
            file["vars/iq"] = (
                h5.ExternalLink("outside.h5", "/iq")
                if defect == "external"
                else h5.SoftLink("/absent")
            )
    with pytest.raises(datafile.FormatError) as caught:
        datafile.read_variable(source, "iq")
    assert str(source) in str(caught.value)


def test_preserves_missing_file_io_error(source: Path) -> None:
    with pytest.raises(FileNotFoundError) as caught:
        datafile.read_variable(source.with_name("absent.h5"), "iq")
    assert caught.value.errno == errno.ENOENT
