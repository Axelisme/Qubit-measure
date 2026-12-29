"""Generic container public API and HDF5 wire contracts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from zcu_tools import datafile


def _dataset(file: h5py.File, name: str) -> h5py.Dataset:
    node = file[name]
    if not isinstance(node, h5py.Dataset):
        raise TypeError(f"{name}: expected dataset")
    return node


def _container() -> datafile.ContainerV4:
    return datafile.ContainerV4(
        {}, {}, {}, datafile.ContainerAttrs("4.0", "synthetic", None, {})
    )


def test_validate_variable_accepts_numeric_axes_and_scalar_without_mutation() -> None:
    values = np.array([1 + 2j, complex(np.nan, 0)])
    points = np.array([0.0, 1.0])
    variable = datafile.Variable(values, (datafile.Axis("x", "", points),), "V")

    assert datafile.validate_variable(variable) is None
    assert datafile.validate_variable(datafile.Variable(np.array(3), (), "")) is None
    np.testing.assert_array_equal(values, [1 + 2j, complex(np.nan, 0)])
    np.testing.assert_array_equal(points, [0.0, 1.0])


@pytest.mark.parametrize(
    ("values", "axes", "message"),
    [
        (np.array(["3"]), (datafile.Axis("x", "", np.array([0])),), "dtype"),
        (np.ones(1), (), "shape"),
        (np.ones(1), (datafile.Axis("x/y", "", np.array([0])),), "name"),
        (np.ones(1), (datafile.Axis("x", "", np.array(["0"])),), "axis dtype"),
        (np.ones(1), (datafile.Axis("x", "", np.array([[0]])),), "axis shape"),
        (np.ones(2), (datafile.Axis("x", "", np.array([0])),), "axis shape"),
        (
            np.ones((1, 1)),
            (datafile.Axis("x", "", np.array([0])),) * 2,
            "duplicate axis",
        ),
    ],
)
def test_validate_variable_rejects_invalid_current_structure(
    values: np.ndarray, axes: tuple[datafile.Axis, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        datafile.validate_variable(datafile.Variable(values, axes, ""))


def test_namespaces_roundtrip_and_detached_groups(tmp_path: Path) -> None:
    source = tmp_path / "source.h5"
    with h5py.File(source, "w") as file:
        group = file.create_group("custom")
        group.attrs["label"] = "opaque"
        group.create_dataset("nested/counts", data=[7, 9])
    path = tmp_path / "container.h5"
    container = replace(
        _container(),
        vars={
            "frequency": datafile.DataArray([2.0, 4.0], unit="Hz"),
            "signal": datafile.DataArray(
                [1 + 2j, 3 + 4j], dims=("frequency",), unit="V"
            ),
        },
        docs={"custom": {"nested": [None, True, {"unknown": "保留"}]}},
        groups={"opaque": datafile.GroupSource(source, "/custom")},
    )
    datafile.save_v4(path, container)
    loaded = datafile.load_v4(path)
    path.unlink()
    source.unlink()
    rewritten = tmp_path / "rewritten.h5"
    datafile.save_v4(rewritten, loaded)
    actual = datafile.load_v4(rewritten)
    np.testing.assert_array_equal(actual.vars["signal"].values, [1 + 2j, 3 + 4j])
    assert actual.vars["signal"].dims == ("frequency",)
    np.testing.assert_array_equal(actual.vars["frequency"].values, [2.0, 4.0])
    assert actual.docs == {"custom": {"nested": [None, True, {"unknown": "保留"}]}}
    with h5py.File(rewritten, "r") as file:
        assert file.attrs["format"] == "zcu.container"
        assert file.attrs["format_version"] == "4.0"
        assert file["groups/opaque"].attrs["label"] == "opaque"
        np.testing.assert_array_equal(file["groups/opaque/nested/counts"], [7, 9])
        np.testing.assert_array_equal(
            _dataset(file, "vars/signal").attrs["dims"], ["frequency"]
        )


@pytest.mark.parametrize("namespace", ["vars", "docs", "groups"])
def test_empty_namespaces_and_scalar(tmp_path: Path, namespace: str) -> None:
    path = tmp_path / "empty.h5"
    datafile.save_v4(path, _container())
    assert getattr(datafile.load_v4(path), namespace) == {}
    datafile.save_v4(
        path,
        replace(_container(), vars={"scalar": datafile.DataArray(3, dims=())}),
        replace=True,
    )
    assert datafile.load_v4(path).vars["scalar"].values == 3


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "a\x00b"])
@pytest.mark.parametrize("namespace", ["vars", "docs", "groups"])
def test_invalid_names_fail_before_publication(
    tmp_path: Path, name: str, namespace: str
) -> None:
    path = tmp_path / "invalid.h5"
    container = _container()
    if namespace == "vars":
        container = replace(container, vars={name: datafile.DataArray(1, dims=())})
    elif namespace == "docs":
        container = replace(container, docs={name: {}})
    else:
        container = replace(
            container, groups={name: datafile.GroupSource(path, "/custom")}
        )
    with pytest.raises(ValueError, match="name"):
        datafile.save_v4(path, container)
    assert not path.exists()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_json_is_rejected_without_replacing(
    tmp_path: Path, value: float
) -> None:
    path = tmp_path / "valid.h5"
    datafile.save_v4(path, replace(_container(), docs={"doc": {"value": 2}}))
    with pytest.raises(ValueError, match="JSON|finite"):
        datafile.save_v4(
            path, replace(_container(), docs={"doc": {"nested": [value]}}), replace=True
        )
    assert datafile.load_v4(path).docs["doc"] == {"value": 2}


def test_inspect_reports_structure_without_decoding_arrays_or_documents(
    tmp_path: Path,
) -> None:
    path = tmp_path / "schema.h5"
    datafile.save_v4(
        path,
        replace(
            _container(),
            vars={
                "matrix": datafile.DataArray(
                    np.ones((2, 2), dtype=np.int16), ("State", "State"), "A"
                )
            },
        ),
    )
    with h5py.File(path, "r+") as file:
        # Invalid UTF-8 makes an accidental read observable even for a tiny dataset.
        labels = file.create_dataset("vars/State", data=np.array([b"g", b"\xff"]))
        labels.attrs["dims"] = ["State"]
        labels.attrs["unit"] = ""
        file.create_dataset("docs/note", data="not JSON")
        file.create_group("groups/raw")

    info = datafile.inspect(path)
    matrix = info.vars["matrix"]
    assert matrix.shape == (2, 2)
    assert matrix.dims == ("State", "State")
    assert matrix.dtype == np.dtype("int16")
    assert matrix.unit == "A"
    assert info.vars["State"].shape == (2,)
    assert info.docs == ("note",)
    assert info.groups == ("raw",)
    assert info.attrs.producer == "synthetic"


@pytest.mark.parametrize("dims", [("x",), ("x", "x"), ("x", "sample"), ("", "y")])
def test_inspect_rejects_invalid_dimension_layouts(
    tmp_path: Path, dims: tuple[str, ...]
) -> None:
    path = tmp_path / "grid.h5"
    datafile.save_v4(
        path,
        replace(
            _container(),
            vars={
                "sample": datafile.DataArray([0, 1]),
                "grid": datafile.DataArray(np.zeros((2, 3)), ("x", "y")),
            },
        ),
    )
    with h5py.File(path, "r+") as file:
        file["vars/grid"].attrs["dims"] = list(dims)
    with pytest.raises(datafile.FormatError, match="dimension|dims"):
        datafile.inspect(path)


def test_inspect_rejects_unsupported_dataset_dtype(tmp_path: Path) -> None:
    path = tmp_path / "compound.h5"
    datafile.save_v4(path, _container())
    with h5py.File(path, "r+") as file:
        dataset = file.create_dataset("vars/point", (2,), dtype=[("x", "f8")])
        dataset.attrs["dims"] = ["point"]
        dataset.attrs["unit"] = ""
    with pytest.raises(datafile.FormatError, match="dtype"):
        datafile.inspect(path)


def test_forward_minor_attrs_survive_load_modify_save(tmp_path: Path) -> None:
    path = tmp_path / "future.h5"
    attrs = datafile.ContainerAttrs(
        "4.7", "original", "original-kind", {"unknown": "保留", "count": 2}
    )
    datafile.save_v4(path, replace(_container(), attrs=attrs))
    loaded = datafile.load_v4(path)
    assert loaded.attrs == attrs
    rewritten = tmp_path / "rewritten.h5"
    datafile.save_v4(rewritten, replace(loaded, docs={"new": {"ok": True}}))
    assert datafile.load_v4(rewritten).attrs == attrs
    for version in ("3.0", "5.0", "4.invalid"):
        with pytest.raises(datafile.FormatError, match="version|major"):
            datafile.save_v4(
                tmp_path / "invalid-version.h5",
                replace(loaded, attrs=replace(attrs, format_version=version)),
            )


@pytest.mark.parametrize("with_groups", [False, True])
def test_future_extensions_survive_detached_edit_and_rewrite(
    tmp_path: Path, with_groups: bool
) -> None:
    source = tmp_path / "future.h5"
    datafile.save_v4(
        source,
        datafile.ContainerV4(
            vars={"sample": datafile.DataArray([2])},
            docs={"note": {"value": 1}},
            groups={},
            attrs=datafile.ContainerAttrs("4.7", "synthetic", None, {}),
        ),
    )
    with h5py.File(source, "r+") as file:
        file["vars/sample"].attrs["future_scale"] = 0.5
        file["docs"].attrs["future_namespace"] = "documents"
        file["groups"].attrs["future_namespace"] = "opaque"
        file["docs/note"].attrs["future_hint"] = np.array([3, 5], dtype="i2")
        if with_groups:
            group = file.create_group("groups/extension")
            group.attrs["label"] = "preserved"
            group.create_dataset("counts", data=[7, 9])
    loaded = datafile.load_v4(source)
    source.unlink()
    destination = tmp_path / "edited.h5"
    datafile.save_v4(destination, replace(loaded, docs={"note": {"value": 2}}))
    assert datafile.load_v4(destination).docs["note"] == {"value": 2}
    with h5py.File(destination, "r") as file:
        assert file.attrs["format_version"] == "4.7"
        assert file["vars/sample"].attrs.get("future_scale") == 0.5
        assert file["docs"].attrs.get("future_namespace") == "documents"
        assert file["groups"].attrs.get("future_namespace") == "opaque"
        np.testing.assert_array_equal(file["docs/note"].attrs["future_hint"], [3, 5])
        if with_groups:
            assert file["groups/extension"].attrs["label"] == "preserved"
            np.testing.assert_array_equal(file["groups/extension/counts"], [7, 9])


@pytest.mark.parametrize("target", ["groups/b/data", "vars/signal"])
def test_detached_rewrite_preserves_canonical_reference_targets(
    tmp_path: Path, target: str
) -> None:
    source = tmp_path / "references.h5"
    variable = datafile.DataArray([1.0, 2.0], dims=("x",), unit="V")
    datafile.save_v4(source, replace(_container(), vars={"signal": variable}))
    with h5py.File(source, "r+") as file:
        group = file.create_group("groups/a")
        file.create_dataset("groups/b/data", data=[7, 9])
        group.attrs["target"] = file[target].ref
        group.create_dataset(
            "references", data=[file[target].ref], dtype=h5py.ref_dtype
        )
    loaded = datafile.load_v4(source)
    source.unlink()
    destination = tmp_path / "rewritten.h5"
    changed = replace(variable, values=np.array([4.0, 8.0]))
    datafile.save_v4(destination, replace(loaded, vars={"signal": changed}))
    with h5py.File(destination, "r") as file:
        canonical = file[target]
        assert file[file["groups/a"].attrs["target"]].id == canonical.id
        assert file[_dataset(file, "groups/a/references")[0]].id == canonical.id
        np.testing.assert_array_equal(file["vars/signal"], [4.0, 8.0])


@pytest.mark.parametrize("target", ["vars/signal", "vars/x"])
def test_dtype_change_keeps_object_and_region_references_canonical(
    tmp_path: Path, target: str
) -> None:
    source = tmp_path / "dtype.h5"
    arrays = {
        "signal": datafile.DataArray([1, 2, 3, 4], dims=("x",), unit="V"),
        "x": datafile.DataArray([0, 1, 2, 3], unit="s"),
    }
    datafile.save_v4(source, replace(_container(), vars=arrays))
    with h5py.File(source, "r+") as file:
        dataset = _dataset(file, target)
        group = file.create_group("groups/references")
        group.attrs["object"] = dataset.ref
        group.attrs["region"] = dataset.regionref[1::2]
        group.create_dataset("objects", data=[dataset.ref], dtype=h5py.ref_dtype)
        group.create_dataset(
            "regions", data=[dataset.regionref[1::2]], dtype=h5py.regionref_dtype
        )
    loaded = datafile.load_v4(source)
    source.unlink()
    changed = {
        "signal": datafile.DataArray([10.5, 20.5, 30.5, 40.5], dims=("x",), unit="mV"),
        "x": datafile.DataArray([0.5, 1.5, 2.5, 3.5], unit="s"),
    }
    destination = tmp_path / "rewritten.h5"
    datafile.save_v4(destination, replace(loaded, vars=changed))
    expected = [20.5, 40.5] if target == "vars/signal" else [1.5, 3.5]
    with h5py.File(destination, "r") as file:
        canonical = _dataset(file, target)
        assert canonical.dtype == np.dtype("float64")
        group = file["groups/references"]
        for reference in (
            group.attrs["object"],
            _dataset(file, "groups/references/objects")[0],
        ):
            assert file[reference].id == canonical.id
        for region in (
            group.attrs["region"],
            _dataset(file, "groups/references/regions")[0],
        ):
            assert file[region].id == canonical.id
            np.testing.assert_array_equal(canonical[region], expected)
    restored = datafile.load_v4(destination).vars
    assert restored["signal"].unit == "mV"
    np.testing.assert_array_equal(restored["signal"].values, changed["signal"].values)
    np.testing.assert_array_equal(restored["x"].values, changed["x"].values)


def test_opaque_group_references_remain_readable_after_rewrite(tmp_path: Path) -> None:
    source = tmp_path / "opaque.h5"
    with h5py.File(source, "w") as file:
        group = file.create_group("extension")
        target = group.create_dataset("values", data=[7, 9])
        group.attrs["target"] = target.ref
    path = tmp_path / "container.h5"
    datafile.save_v4(
        path,
        replace(
            _container(),
            groups={"extension": datafile.GroupSource(source, "/extension")},
        ),
    )
    loaded = datafile.load_v4(path)
    source.unlink()
    datafile.save_v4(path, loaded, replace=True)
    with h5py.File(path, "r") as file:
        reference = file["groups/extension"].attrs["target"]
        assert reference, "opaque group object references must survive copying"
        np.testing.assert_array_equal(file[reference], [7, 9])


def test_null_root_extension_roundtrips_as_json_scalar(tmp_path: Path) -> None:
    path = tmp_path / "null.h5"
    container = replace(
        _container(),
        attrs=datafile.ContainerAttrs("4.0", "test", None, {"nullable": None}),
    )
    try:
        datafile.save_v4(path, container)
    except ValueError as error:
        pytest.fail(f"JSON null is a supported root scalar: {error}")
    assert datafile.load_v4(path).attrs.extra == {"nullable": None}


def test_unsupported_major_and_nonfinite_wire_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.h5"
    datafile.save_v4(path, replace(_container(), docs={"note": {}}))
    with h5py.File(path, "r+") as file:
        file.attrs["format_version"] = "5.0"
    with pytest.raises(datafile.FormatError, match="5.0"):
        datafile.load_v4(path)
    with h5py.File(path, "r+") as file:
        file.attrs["format_version"] = "4.8"
        _dataset(file, "docs/note")[()] = '{"value": NaN}'
    with pytest.raises(datafile.FormatError, match="JSON|finite"):
        datafile.load_v4(path)
