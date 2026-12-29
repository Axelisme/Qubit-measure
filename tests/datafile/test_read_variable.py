"""Selected Native arrays can be read independently of other content."""

import errno
from pathlib import Path

import h5py as h5
import numpy as np
import pytest
from zcu_tools import datafile


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "one.h5"
    datafile.save_v4(
        path,
        datafile.ContainerV4(
            {
                "iq": datafile.DataArray(
                    [1 + 2j, 3 - 4j], ("Frequency",), "V", {"channels": ["I", "Q"]}
                ),
                "Frequency": datafile.DataArray([4e9, 5e9], unit="Hz"),
            },
            {},
            {},
            datafile.ContainerAttrs("4.9", "tests", None, {}),
        ),
    )
    return path


def test_returns_one_detached_array_despite_unselected_damage(
    source: Path,
) -> None:
    with h5.File(source, "r+") as file:
        del file["vars/Frequency"].attrs["dims"]
        file.create_dataset("docs/cfg", data="not JSON")
        del file["groups"]
    with pytest.raises(datafile.FormatError):
        datafile.load_v4(source)

    variable = datafile.read_variable(source, "iq")
    source.unlink()

    assert variable.unit == "V"
    np.testing.assert_array_equal(variable.values, [1 + 2j, 3 - 4j], strict=True)
    assert variable.dims == ("Frequency",)
    assert variable.attrs == {"channels": ("I", "Q")}


def test_missing_variable_reports_name_and_path(source: Path) -> None:
    with pytest.raises(KeyError, match="absent") as caught:
        datafile.read_variable(source, "absent")
    assert str(source) in str(caught.value)


@pytest.mark.parametrize("name", ["", ".", "..", "iq/values", "a\0b"])
def test_rejects_nonsegment_names_without_io(source: Path, name: str) -> None:
    with pytest.raises(ValueError, match="name"):
        datafile.read_variable(source.with_name("absent.h5"), name)


@pytest.mark.parametrize(
    "defect", ["version", "ancestor", "unit", "null_values", "external", "dangling"]
)
def test_malformed_selected_content_reports_format_error(
    source: Path, defect: str
) -> None:
    with h5.File(source, "r+") as file:
        if defect == "version":
            file.attrs["format_version"] = "3.0"
        elif defect == "ancestor":
            del file["vars"]
            file.create_dataset("vars", data=1)
        elif defect == "unit":
            del file["vars/iq"].attrs["unit"]
        elif defect == "null_values":
            del file["vars/iq"]
            file.create_dataset("vars/iq", data=h5.Empty("f8"))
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
