"""Retire with the offline Zigzag gain converter once no old runs need it."""

import json
from dataclasses import replace
from pathlib import Path

import h5py as h5
import numpy as np
import pytest
from zcu_tools.datafile import (
    Axis,
    Container,
    ContainerAttrs,
    GroupSource,
    JsonObject,
    Variable,
    load,
    save,
)
from zcu_tools.experiment import CfgUnavailableWarning, load_run

from migrations.convert_zigzag_gain import main
from tests._native_support import hdf_dataset, hdf_group, native_metadata
from zcu_lab.v2.twotone.zigzag_scan.gain import ZigZagScanGainExp

LEGACY_TAG = "twotone/ge/zigzag_sweep"
GAIN_TAG = "twotone/zigzag_scan/gain"
RUN_ID = "20261006T010000Z-a1b2c3"


@pytest.fixture
def historical(tmp_path: Path) -> Container:
    opaque = tmp_path / "opaque.h5"
    with h5.File(opaque, "w") as file:
        file.create_group("lab").attrs["note"] = "untouched"
    metadata = native_metadata(LEGACY_TAG).model_dump(mode="json")
    metadata["unprojected"] = {"legacy": [False, None, 7]}
    cfg: JsonObject = {
        "cfg_type": "LegacyLabberCfg",
        "schema_version": "1.2",
        "values": {
            "sweep": {
                "times": [0, 3],
                "gain": {"start": -0.1, "stop": 0.2, "expts": 3},
            },
            "unknown": {"keep_me": [1, None]},
        },
        "unprojected": "cfg extension",
    }
    return Container(
        vars={
            "signal": Variable(
                np.array([[1 + 2j, -3j], [4 - 5j, 6j], [-7 + 8j, 9 - 10j]]),
                (
                    Axis("Sweep value", "a.u.", np.array([-0.1, 0.05, 0.2])),
                    Axis("Times", "a.u.", np.array([0.0, 3.0])),
                ),
                "a.u.",
            ),
            "aux": Variable(np.array(42), (), "count"),
        },
        docs={"metadata": metadata, "cfg": cfg, "other": {"unused": 17}},
        attrs=ContainerAttrs("3.2", "tests", "experiment-run", {"extra": "keep"}),
        groups={"lab": GroupSource(opaque, "/lab")},
    )


def write_source(root: Path, container: Container, *, run_id: str = RUN_ID) -> Path:
    root.mkdir()
    source = root / "data.h5"
    docs = {
        **container.docs,
        "metadata": {**container.docs["metadata"], "run_id": run_id},
    }
    save(source, replace(container, docs=docs))
    return source


def test_previews_then_converts_with_current_load_and_preserves_history(
    tmp_path: Path, historical: Container, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_source(tmp_path / "old", historical)
    ledger = source.parent / "acquired.jsonl"
    ledger.write_bytes(b'{"history":"kept"}\n')
    before = (source.read_bytes(), source.stat().st_mtime_ns, ledger.read_bytes())
    output = tmp_path / "out"
    destination = output / RUN_ID / "data.h5"
    args = ["--output-dir", str(output), str(source)]

    assert main(args) == 0, "A supported old gain run must be ready in dry-run"
    (preview,) = json.loads(capsys.readouterr().out)
    assert preview["source"] == str(source)
    assert preview["destination"] == str(destination)
    assert preview["experiment"] == LEGACY_TAG
    assert preview["target_tag"] == GAIN_TAG
    assert preview["data_status"] == "recognized"
    assert preview["cfg_status"] == "unavailable"
    assert preview["status"] == "ready"
    assert not output.exists()

    assert main([*args, "--write"]) == 0
    (written,) = json.loads(capsys.readouterr().out)
    assert written["status"] == "converted"
    assert (
        source.read_bytes(),
        source.stat().st_mtime_ns,
        ledger.read_bytes(),
    ) == before
    assert list(output.rglob("*.h5")) == [destination]

    with pytest.warns(CfgUnavailableWarning, match="LegacyLabberCfg"):
        record, snapshot = load_run(destination, spec=ZigZagScanGainExp.AXES_SPEC)
    assert record.cfg is None
    assert snapshot.roles == {"qubit": "Q1"}
    np.testing.assert_array_equal(record.result.times, [0, 3], strict=True)
    np.testing.assert_array_equal(record.result.values, [-0.1, 0.05, 0.2], strict=True)
    np.testing.assert_array_equal(
        record.result.signals,
        [[1 + 2j, 4 - 5j, -7 + 8j], [-3j, 6j, 9 - 10j]],
        strict=True,
    )
    result = load(destination)
    assert result.docs == {
        **historical.docs,
        "metadata": {**historical.docs["metadata"], "experiment": GAIN_TAG},
    }
    assert result.attrs == historical.attrs
    assert result.vars["aux"].values.item() == 42
    assert set(result.vars) == {"aux", "data"}
    assert set(result.groups) == {"lab"}
    with h5.File(destination, "r") as file:
        assert hdf_group(file, "/groups/lab").attrs["note"] == "untouched"


@pytest.mark.parametrize(
    ("defect", "cfg_status", "target", "values_checked"),
    [
        ("missing", "missing", None, True),
        ("broken_json", "invalid", None, False),
        ("bad_envelope", "invalid", GAIN_TAG, True),
        ("no_subtype", "unresolved", None, True),
        ("ambiguous", "unresolved", None, True),
        ("length", "unresolved", None, True),
        ("modern_cfg", "unsupported", None, True),
    ],
)
def test_cfg_cannot_erase_recognition_or_publish_without_loadable_evidence(
    tmp_path: Path,
    historical: Container,
    capsys: pytest.CaptureFixture[str],
    defect: str,
    cfg_status: str,
    target: str | None,
    values_checked: bool,
) -> None:
    docs = dict(historical.docs)
    cfg = dict(docs["cfg"])
    if defect == "missing":
        del docs["cfg"]
    else:
        docs["cfg"] = cfg
    if defect == "bad_envelope":
        del cfg["schema_version"]
    if defect == "no_subtype":
        cfg["values"] = {"sweep": {"times": [0, 3]}}
    if defect == "ambiguous":
        cfg["values"] = {"sweep": {"gain": {"expts": 3}, "freq": {"expts": 3}}}
    if defect == "length":
        cfg["values"] = {"sweep": {"length": {"expts": 3}}}
    if defect == "modern_cfg":
        cfg["cfg_type"] = "ZigZagScanCfg"
    source = write_source(tmp_path / "old", replace(historical, docs=docs))
    if defect == "broken_json":
        with h5.File(source, "r+") as file:
            hdf_dataset(file, "/docs/cfg")[()] = "not JSON"
    before = source.read_bytes()
    output = tmp_path / "out"

    assert main(["--write", "--output-dir", str(output), str(source)]) == 1
    (row,) = json.loads(capsys.readouterr().out)
    assert row["experiment"] == LEGACY_TAG
    assert row["data_status"] == "recognized"
    assert row["values_checked"] is values_checked
    assert row["cfg_status"] == cfg_status
    assert row["target_tag"] == target
    assert row["destination"] is None
    assert row["status"] == "pending"
    assert "cfg" in row["reason"]
    assert not output.exists()
    assert source.read_bytes() == before


@pytest.mark.parametrize(
    ("defect", "data_status", "diagnostic"),
    [
        ("native_layout", "unsupported", "layout"),
        ("fractional_counts", "recognized", "Times"),
        ("overflow_counts", "recognized", "Times"),
    ],
)
def test_data_outside_historical_layout_is_not_repaired_from_cfg(
    tmp_path: Path,
    historical: Container,
    capsys: pytest.CaptureFixture[str],
    defect: str,
    data_status: str,
    diagnostic: str,
) -> None:
    signal = historical.vars["signal"]
    gain, times = signal.axes
    if defect == "native_layout":
        variables = {
            "data": replace(signal, values=signal.values.T, axes=(times, gain))
        }
    else:
        stored_times = np.array(
            [0.0, 1.5 if defect == "fractional_counts" else float(2**63)]
        )
        variables = {
            "signal": replace(signal, axes=(gain, times._replace(values=stored_times)))
        }
    source = write_source(tmp_path / "old", replace(historical, vars=variables))
    output = tmp_path / "out"

    assert main(["--write", "--output-dir", str(output), str(source)]) == 1
    (row,) = json.loads(capsys.readouterr().out)
    assert row["experiment"] == LEGACY_TAG
    assert row["data_status"] == data_status
    assert row["values_checked"] is False
    assert row["cfg_status"] == "not_checked"
    assert row["target_tag"] is None
    assert diagnostic in row["reason"]
    assert not output.exists()


@pytest.mark.parametrize("conflict", ["duplicate", "occupied", "blocked", "symlink"])
def test_destination_conflict_cancels_every_write_in_the_batch(
    tmp_path: Path,
    historical: Container,
    capsys: pytest.CaptureFixture[str],
    conflict: str,
) -> None:
    first_id = "20261006T010000Z-first1"
    first = write_source(tmp_path / "first", historical, run_id=first_id)
    second = write_source(tmp_path / "second", historical)
    output = tmp_path / "out"
    destination = output / RUN_ID / "data.h5"
    sources = [first, second]
    if conflict == "duplicate":
        sources.append(write_source(tmp_path / "duplicate", historical))
    elif conflict == "occupied":
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b"Existing copy")
    elif conflict == "blocked":
        output.mkdir()
        destination.parent.write_bytes(b"Not a directory")
    else:
        output.mkdir()
        destination.parent.symlink_to(second.parent, target_is_directory=True)

    before = {source: source.read_bytes() for source in sources}
    args = ["--output-dir", str(output), *(str(source) for source in sources)]
    for flags in ([], ["--write"]):
        assert main([*flags, *args]) == 2
        rows = json.loads(capsys.readouterr().out)
        assert len(rows) == len(sources)
        assert rows[0]["status"] == "ready"
        assert rows[1]["status"] == "conflict"
        assert rows[1]["destination"] == str(destination)
        assert rows[1]["reason"]
        assert not (output / first_id).exists()
    assert {source: source.read_bytes() for source in sources} == before
    if conflict == "duplicate":
        assert not output.exists()
    if conflict == "occupied":
        assert destination.read_bytes() == b"Existing copy"
    if conflict == "blocked":
        assert destination.parent.read_bytes() == b"Not a directory"
