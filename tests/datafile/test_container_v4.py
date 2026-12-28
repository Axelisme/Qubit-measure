from __future__ import annotations

from pathlib import Path

import h5py as h5
import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools import datafile


@pytest.mark.parametrize(
    ("coordinate", "dims", "shape"),
    [
        ([1.0], ("Step",), (2,)),
        (["g", "e"], ("Step",), (2,)),
        ([1.0, 2.0], ("Step", "Step"), (2, 2)),
    ],
)
def test_variable_projection_rejects_incompatible_axes(coordinate, dims, shape):
    arrays = {
        "Step": datafile.DataArray(coordinate),
        "Signal": datafile.DataArray(np.ones(shape), dims=dims),
    }
    with pytest.raises(ValueError, match="Step"):
        datafile.variable_from_array(arrays, "Signal")


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (True, np.array(True)),
        (0, np.array(0, dtype=np.int64)),
        (1.5, np.array(1.5, dtype=np.float64)),
        (1 + 2j, np.array(1 + 2j, dtype=np.complex128)),
        ("µs", np.array("µs")),
        ([2, 3], np.array([2, 3], dtype=np.int64)),
        (("g", "熱"), np.array(["g", "熱"])),
        (np.array([3], dtype=np.float32), np.array([3], dtype=np.float32)),
    ],
)
def test_data_array_normalizes_values_without_losing_type(
    values: datafile.ArrayValues,
    expected: NDArray[np.generic],
) -> None:
    dims = () if expected.ndim == 0 else ("Point",)
    data = datafile.DataArray(values, dims=dims)
    np.testing.assert_array_equal(data.values, expected)
    assert data.values.dtype == expected.dtype
    assert data.dims == dims


def test_native_v4_is_self_describing_without_the_optional_signal(
    tmp_path: Path,
) -> None:
    path = tmp_path / "data.h5"
    container = datafile.ContainerV4(
        vars={
            "Tone": datafile.DataArray(["g", "熱"]),
            "Frequency": datafile.DataArray(
                np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
                dims=("Tone", "Frequency point"),
                unit="Hz",
            ),
            "Detune": datafile.DataArray(0.0, dims=(), unit="Hz"),
            "Confusion": datafile.DataArray(
                np.array([[0.9, 0.1], [0.2, 0.8]]),
                dims=("Tone", "Tone"),
                attrs={
                    "dims": ["True class", "Predicted class"],
                    "unit": "%",
                    "attrs.unit": "literal prefix",
                    "empty": (),
                    "count": 0,
                    "labels": ("g", "熱"),
                    "flags": (True, False),
                    "indices": (0, 1),
                    "weights": (0.1, 0.9),
                },
            ),
        },
        docs={"cfg": {"reps": 9}, "metadata": {"tag": "test/example"}},
        groups={},
        attrs=datafile.ContainerAttrs("4.0", "test", "run", {"extension": True}),
    )
    datafile.save_v4(path, container)
    with h5.File(path, "r") as file:
        assert file.attrs["format"] == "zcu.container"
        assert file.attrs["format_version"] == "4.0"
        assert isinstance(frequency := file["/vars/Frequency"], h5.Dataset)
        np.testing.assert_array_equal(
            frequency.attrs["dims"], ["Tone", "Frequency point"]
        )
        assert frequency.attrs["unit"] == "Hz"
        assert isinstance(detune := file["/vars/Detune"], h5.Dataset)
        assert detune.shape == ()
        np.testing.assert_array_equal(detune.attrs["dims"], np.empty(0, dtype=str))
        assert isinstance(confusion := file["/vars/Confusion"], h5.Dataset)
        np.testing.assert_array_equal(
            confusion.attrs["attrs.empty"], np.empty(0, dtype=np.uint8)
        )
        assert confusion.attrs["attrs.unit"] == "%"
        assert confusion.attrs["attrs.attrs.unit"] == "literal prefix"
        assert confusion.attrs["unit"] == ""

    loaded = datafile.load_v4(path)
    assert loaded.docs == container.docs
    assert loaded.attrs == container.attrs
    assert set(loaded.vars) == {"Tone", "Frequency", "Detune", "Confusion"}
    for name, array in loaded.vars.items():
        expected = container.vars[name]
        np.testing.assert_array_equal(array.values, expected.values)
        assert array.values.dtype == expected.values.dtype
        assert array.dims == ((name,) if expected.dims is None else expected.dims)
        assert array.unit == expected.unit
        assert array.attrs == expected.attrs


def test_native_versions_select_the_layout_explicitly(tmp_path: Path) -> None:
    path = tmp_path / "old.h5"
    datafile.save(
        path,
        datafile.Container(
            vars={"offset": datafile.Variable(np.array(2), (), "Hz")},
            docs={},
            groups={},
            attrs=datafile.ContainerAttrs("3.0", "test", None, {}),
        ),
    )
    assert datafile.load(path).vars["offset"].values.item() == 2
    with pytest.raises(datafile.FormatError, match="expected major 4"):
        datafile.load_v4(path)

    with h5.File(path, "r+") as file:
        file.attrs["format_version"] = "4.0"
    with pytest.raises(datafile.FormatError, match="expected major 3"):
        datafile.load(path)
    with pytest.raises(datafile.FormatError, match="/vars/offset: expected dataset"):
        datafile.load_v4(path)


def test_v4_doc_selection_does_not_read_variables(tmp_path: Path) -> None:
    path = tmp_path / "data.h5"
    with h5.File(path, "w") as file:
        file.attrs.update(format="zcu.container", format_version="4.1", producer="test")
        file.create_dataset("vars", data=1)  # Invalid for full container loading.
        file.create_dataset("docs/metadata", data='{"tag":"test/example"}')
        file.create_dataset("docs/bad", data="not JSON")

    with pytest.raises(datafile.FormatError, match="expected major 3"):
        datafile.read_doc(path, "metadata")
    assert datafile.read_doc(path, "metadata", major=4) == {"tag": "test/example"}
    docs = datafile.read_docs(path, ("metadata", "bad", "missing"), major=4)
    assert docs["metadata"] == {"tag": "test/example"}
    assert isinstance(docs["bad"], datafile.FormatError)
    assert isinstance(docs["missing"], KeyError)


@pytest.mark.parametrize("shape", [(2, 3), (3, 3)])
def test_conflicting_dimensions_are_rejected_at_their_scope(
    tmp_path: Path,
    shape: tuple[int, int],
) -> None:
    if shape == (2, 3):
        with pytest.raises(ValueError, match="dimension 'Tone'.*2.*3"):
            datafile.DataArray(np.zeros(shape), dims=("Tone", "Tone"))
    else:
        container = datafile.ContainerV4(
            vars={
                "Tone": datafile.DataArray([0, 1]),
                "Counts": datafile.DataArray(np.zeros(shape), dims=("Tone", "Tone")),
            },
            docs={},
            groups={},
            attrs=datafile.ContainerAttrs("4.0", "test", None, {}),
        )
        path = tmp_path / "data.h5"
        with pytest.raises(ValueError, match="dimension 'Tone'.*2.*3"):
            datafile.save_v4(path, container)
        assert not path.exists()


@pytest.mark.parametrize(
    "values",
    [["g", 0], np.array([1], dtype=object), np.array([(1,)], dtype=[("x", "i4")])],
)
def test_data_array_rejects_values_that_require_implicit_coercion(
    values: datafile.ArrayValues,
) -> None:
    with pytest.raises(ValueError, match="homogeneous|unsupported array dtype"):
        datafile.DataArray(values)


def test_data_array_rejects_mixed_annotations() -> None:
    with pytest.raises(ValueError, match="attribute 'readouts' must be homogeneous"):
        datafile.DataArray([1], attrs={"readouts": ["r1", 2]})


@pytest.mark.parametrize(
    ("key", "attribute"), [("dims", "x"), ("attrs.roles", np.zeros((1, 1)))]
)
def test_v4_reader_rejects_malformed_array_attributes(
    tmp_path: Path,
    key: str,
    attribute: str | NDArray[np.generic],
) -> None:
    path = tmp_path / "data.h5"
    with h5.File(path, "w") as file:
        file.attrs.update(format="zcu.container", format_version="4.0", producer="test")
        file.create_group("docs")
        file.create_group("groups")
        array = file.create_dataset("vars/x", data=[0])
        array.attrs["dims"] = ["x"]
        array.attrs["unit"] = ""
        array.attrs[key] = attribute
    with pytest.raises(datafile.FormatError, match=rf"{path}.*?/vars/x.*{key}"):
        datafile.load_v4(path)
