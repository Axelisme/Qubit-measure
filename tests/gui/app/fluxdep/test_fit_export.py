"""Standalone predictor export through the script-facing contract."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.gui.app.fluxdep.core import export_fluxdep_fit
from zcu_tools.resources.fluxdep_session_file import FluxdepAlignment, FluxdepSpectrum
from zcu_tools.resources.predictor_file import load_predictor_file

PARAMS = (5.0, 1.2, 0.4)


@pytest.fixture
def scans() -> dict[str, FluxdepSpectrum]:
    coil = FluxdepSpectrum(
        spec_type="OneTone",
        device="coil",
        unit="A",
        dev_values=np.array([-0.1, 0.1]),
        freqs_ghz=np.array([4.0]),
        signals=np.zeros((2, 1), dtype=complex),
        alignment=FluxdepAlignment(half=0.01, integer=-0.04, period=0.1),
        device_snapshot={
            "coil": {"value": 8.0, "unit": "V"},
            "local": {"value": 0.2, "unit": "V"},
        },
        flux_jump=True,
    )
    local = replace(
        coil,
        device="local",
        unit="a.u.",
        alignment=FluxdepAlignment(half=0.1, integer=-0.4, period=1.0),
        device_snapshot={
            "coil": {"value": 0.0, "unit": "native"},
            "local": {"value": 9.0, "unit": "A"},
        },
        flux_jump=False,
    )
    return {"coil sweep": coil, "local sweep": local}


def test_standalone_export_writes_signed_frame_and_replaces_predictor(
    tmp_path: Path, scans: dict[str, FluxdepSpectrum]
) -> None:
    path = tmp_path / "chosen.json"
    path.write_text("old predictor")

    receipt = export_fluxdep_fit(path, PARAMS, scans)

    predictor = load_predictor_file(path)
    assert predictor.params.to_dict() == dict(
        zip(("EJ", "EC", "EL"), PARAMS, strict=True)
    )
    assert predictor.flux.offset == pytest.approx(0.4)
    assert predictor.flux.period == pytest.approx({"coil": -0.1, "local": 1.0})
    assert predictor.flux.unit == {"coil": "A", "local": "V"}
    assert receipt.savepath == path
    assert receipt.params == PARAMS
    assert receipt.frame == predictor.flux.to_frame()
    assert receipt.spectrums == ("coil sweep", "local sweep")
    assert receipt.component is None
    assert receipt.period_changes == {}
    assert receipt.warnings == ()
    assert list(tmp_path.iterdir()) == [path]


def test_unaligned_flux_jump_changes_frame_without_exporting_its_device(
    tmp_path: Path, scans: dict[str, FluxdepSpectrum]
) -> None:
    coil, local = scans.values()
    jump = replace(coil, device="ignored", alignment=None)
    split = {"coil sweep": coil, "unaligned jump": jump, "local sweep": local}

    receipt = export_fluxdep_fit(tmp_path / "segmented.json", PARAMS, split)

    assert receipt.spectrums == ("coil sweep", "local sweep")
    assert receipt.frame.offset == pytest.approx(0.4)
    assert {name: dev.period for name, dev in receipt.frame.devices.items()} == {
        "coil": 0.1,
        "local": 1.0,
    }
    assert any(
        "coil" in warning and "direction" in warning for warning in receipt.warnings
    )


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("invalid", ["unit", "params"])
def test_validation_failure_leaves_destination_and_directory_intact(
    tmp_path: Path, scans: dict[str, FluxdepSpectrum], *, existing: bool, invalid: str
) -> None:
    path = tmp_path / "predictor.json"
    if existing:
        path.write_bytes(b"previous contents")
    params = PARAMS
    if invalid == "unit":
        local = scans["local sweep"]
        scans["local sweep"] = replace(
            local, device_snapshot={"coil": {"value": 0.0, "unit": "V"}}
        )
        message = "coil.*(?:'A'.*'V'|'V'.*'A')"
    else:
        params = (float("inf"), 1.2, 0.4)
        message = "EJ.*finite"

    with pytest.raises(ValueError, match=message):
        export_fluxdep_fit(path, params, scans)

    if existing:
        assert path.read_bytes() == b"previous contents"
    assert list(tmp_path.iterdir()) == ([path] if existing else [])
