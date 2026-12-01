"""Public FAST-DRAG design file and naming contracts."""

import json
from pathlib import Path

import pytest
from zcu_tools.resources.fast_drag_design_file import (
    FastDragAvoidLine,
    FastDragDesignFile,
    FastDragDesignSource,
    default_fast_drag_name,
    load_fast_drag_design_file,
    save_fast_drag_design_file,
    unique_fast_drag_name,
)


@pytest.fixture
def design() -> FastDragDesignFile:
    return FastDragDesignFile(
        duration_ns=80.13,
        design_carrier_mhz=4772.093,
        avoid=(
            FastDragAvoidLine(
                freq_mhz=4751.2, half_width_mhz=0.3, weight=2.5, photons=1
            ),
            FastDragAvoidLine(
                freq_mhz=4769.8, half_width_mhz=0.0, weight=0.0, photons=2
            ),
        ),
        i_weights=(0.75, -0.25, 0.1),
        beta_ns=-1.125,
        source=FastDragDesignSource(created_at="2026-12-02T15:22:10+08:00"),
    )


@pytest.fixture
def wire_document() -> dict[str, object]:
    return {
        "format": "zcu.fast_drag_design",
        "version": 1,
        "duration_ns": 80.13,
        "design_carrier_mhz": 4772.093,
        "avoid": [
            {"freq_mhz": 4751.2, "half_width_mhz": 0.3, "weight": 2.5, "photons": 1},
            {"freq_mhz": 4769.8, "half_width_mhz": 0.0, "weight": 0.0, "photons": 2},
        ],
        "i_weights": [0.75, -0.25, 0.1],
        "beta_ns": -1.125,
        "source": {"created_at": "2026-12-02T15:22:10+08:00"},
    }


def test_save_and_reload_design_without_overwriting_existing_file(
    tmp_path: Path, design: FastDragDesignFile, wire_document: dict[str, object]
) -> None:
    path = tmp_path / "fast_drag_designs" / "design.json"

    save_fast_drag_design_file(path, design)
    first_bytes = path.read_bytes()
    assert json.loads(first_bytes) == wire_document
    assert load_fast_drag_design_file(path) == design

    with pytest.raises(FileExistsError):
        save_fast_drag_design_file(path, design)
    assert path.read_bytes() == first_bytes


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("format", "zcu.predictor"),
        ("version", 2),
        ("version", 1.0),
        ("version", True),
        ("duration_ns", "80.13"),
        ("unexpected_field", 1),
    ],
)
def test_load_rejects_invalid_field_by_name(
    tmp_path: Path, wire_document: dict[str, object], field: str, value: object
) -> None:
    path = tmp_path / "design.json"
    path.write_text(json.dumps({**wire_document, field: value}), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        load_fast_drag_design_file(path)


@pytest.mark.parametrize("field", ["format", "version", "i_weights", "source"])
def test_load_rejects_missing_field_by_name(
    tmp_path: Path, wire_document: dict[str, object], field: str
) -> None:
    path = tmp_path / "design.json"
    del wire_document[field]
    path.write_text(json.dumps(wire_document), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        load_fast_drag_design_file(path)


def _avoid_with(**fields: object) -> tuple[dict[str, object], ...]:
    return (
        {"freq_mhz": -20, "half_width_mhz": 0, "weight": 1, "photons": 2, **fields},
    )


@pytest.mark.parametrize(
    ("field", "value", "error_field"),
    [
        ("duration_ns", 0, "duration_ns"),
        ("design_carrier_mhz", -1, "design_carrier_mhz"),
        ("design_carrier_mhz", float("inf"), "design_carrier_mhz"),
        ("avoid", _avoid_with(freq_mhz=float("nan")), r"avoid\.0\.freq_mhz"),
        ("avoid", _avoid_with(half_width_mhz=-1), r"avoid\.0\.half_width_mhz"),
        ("avoid", _avoid_with(weight=-1), r"avoid\.0\.weight"),
        ("avoid", _avoid_with(photons=3), r"avoid\.0\.photons"),
        ("avoid", _avoid_with(photons=True), r"avoid\.0\.photons"),
        (
            "avoid",
            ({"freq_mhz": -20, "half_width_mhz": 0, "photons": 2},),
            r"avoid\.0\.weight",
        ),
        ("i_weights", (), "i_weights"),
        ("i_weights", (1,) * 8, "i_weights"),
        ("i_weights", (0.5, float("-inf")), r"i_weights\.1"),
        ("beta_ns", float("nan"), "beta_ns"),
        ("source", {"created_at": "2026-12-02T15:22:10"}, r"source\.created_at"),
        ("source", {"created_at": "2026-02-30T15:22:10Z"}, r"source\.created_at"),
        ("source", {}, r"source\.created_at"),
    ],
)
def test_invalid_design_names_field_on_load_and_construction(
    tmp_path: Path,
    design: FastDragDesignFile,
    field: str,
    value: object,
    error_field: str,
) -> None:
    candidate = {**design.model_dump(), field: value}
    path = tmp_path / "design.json"
    path.write_text(json.dumps(candidate), encoding="utf-8")

    with pytest.raises(ValueError, match=error_field):
        load_fast_drag_design_file(path)
    with pytest.raises(ValueError, match=error_field):
        FastDragDesignFile.model_validate(candidate)


def test_save_validates_before_creating_directory(
    tmp_path: Path, design: FastDragDesignFile
) -> None:
    invalid = design.model_copy(update={"beta_ns": float("nan")})
    path = tmp_path / "fast_drag_designs" / "design.json"

    with pytest.raises(ValueError, match="beta_ns"):
        save_fast_drag_design_file(path, invalid)

    assert not path.parent.exists()


def test_default_name_rounds_duration_and_carrier_with_p_as_decimal_point() -> None:
    assert default_fast_drag_name(80.13, 4772.093) == "fast_drag_80p13ns_4772p093MHz"
    assert default_fast_drag_name(80.126, 0.0) == "fast_drag_80p13ns_0p000MHz"


def test_unique_name_uses_first_unused_suffix_for_design_files(
    tmp_path: Path, design: FastDragDesignFile
) -> None:
    base = "fast_drag_80p13ns_4772p093MHz"
    for expected in (base, f"{base}_2", f"{base}_3"):
        occupied = {path.stem for path in tmp_path.glob("*.json")}
        name = unique_fast_drag_name(base, occupied)
        assert name == expected
        save_fast_drag_design_file(tmp_path / f"{name}.json", design)
