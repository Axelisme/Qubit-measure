"""Observable flux-frame derivation from aligned spectra."""

from dataclasses import replace

import pytest
from zcu_tools.analysis.fluxdep.flux_frame import (
    FrameScan,
    derive_flux_frame,
    plan_period_writeback,
)


@pytest.fixture
def coil_and_local() -> tuple[FrameScan, FrameScan]:
    return (
        FrameScan(
            "A", "coil", "mA", 1.0, 10.0, {"local": {"value": 0.2, "unit": "V"}}, 0
        ),
        FrameScan(
            "B", "local", "V", 0.1, 1.0, {"coil": {"value": 0.0, "unit": "mA"}}, 0
        ),
    )


def test_writeback_updates_existing_magnitude_and_converts_new_relative_sign(
    coil_and_local: tuple[FrameScan, FrameScan],
) -> None:
    existing = {"coil": 8.0, "unscanned": -2.0}
    plan = plan_period_writeback(existing, derive_flux_frame(coil_and_local))

    assert plan.periods == {"coil": 10.0, "local": -1.0}
    assert plan.warnings == ()
    assert existing == {"coil": 8.0, "unscanned": -2.0}


@pytest.mark.parametrize("name", ["coil", "unscanned"])
@pytest.mark.parametrize("invalid", [0.0, float("nan"), float("inf")])
def test_writeback_rejects_invalid_prior_periods(
    coil_and_local: tuple[FrameScan, FrameScan], name: str, invalid: float
) -> None:
    with pytest.raises(ValueError, match=rf"{name}.*period"):
        plan_period_writeback({name: invalid}, derive_flux_frame(coil_and_local))


@pytest.mark.parametrize("shared", [False, True])
def test_writeback_guesses_positive_without_a_resolved_shared_device(
    coil_and_local: tuple[FrameScan, FrameScan], *, shared: bool
) -> None:
    coil, local = coil_and_local
    existing = {"local": -2.0} if shared else {"unscanned": -2.0}
    scans = (coil, replace(local, segment=1)) if shared else coil_and_local

    plan = plan_period_writeback(existing, derive_flux_frame(scans))

    assert plan.periods["coil"] == 10.0
    assert any("coil" in warning and "positive" in warning for warning in plan.warnings)


def test_writeback_without_existing_periods_uses_derived_directions(
    coil_and_local: tuple[FrameScan, FrameScan],
) -> None:
    plan = plan_period_writeback({}, derive_flux_frame(coil_and_local))

    assert plan.periods == {"coil": -10.0, "local": 1.0}
    assert plan.warnings == ()


@pytest.mark.parametrize("devices", [1, 2])
def test_writeback_without_existing_periods_uses_positive_when_entire_frame_guessed(
    coil_and_local: tuple[FrameScan, FrameScan], devices: int
) -> None:
    coil, local = coil_and_local
    scans = (
        (
            replace(coil, snapshot=None),
            replace(coil, name="jump", half=-1.0, snapshot=None),
        )
        if devices == 1
        else (replace(coil, snapshot=None), replace(local, half=-0.1, snapshot=None))
    )
    derived = derive_flux_frame(scans)
    assert all(device.period < 0 for device in derived.frame.devices.values())

    plan = plan_period_writeback({}, derived)

    assert plan.periods == (
        {"coil": 10.0} if devices == 1 else {"coil": 10.0, "local": 1.0}
    )
    assert any(
        "guess" in warning and "positive" in warning for warning in plan.warnings
    )


def test_writeback_warns_on_contradiction_and_uses_first_solvable_anchor_in_frame_order(
    coil_and_local: tuple[FrameScan, FrameScan],
) -> None:
    coil, local = coil_and_local
    third = FrameScan(
        "C",
        "third",
        "V",
        -0.2,
        2.0,
        {"coil": {"value": 0.0, "unit": "mA"}, "local": {"value": 0.0, "unit": "V"}},
        0,
    )
    derived = derive_flux_frame((coil, local, third))
    # Both anchors imply different signs for third; coil is earlier in the frame
    # but later in the component's mapping.
    plan = plan_period_writeback({"local": 2.0, "coil": 8.0}, derived)

    assert plan.periods == {"coil": 10.0, "local": 1.0, "third": 2.0}
    (warning,) = plan.warnings
    assert "coil" in warning and "local" in warning and "conflict" in warning


def test_writeback_skips_unresolved_anchor_and_uses_next_shared_device() -> None:
    scans = (
        FrameScan("A", "ambiguous", "A", 0.0, 10.0, {}, 0),
        FrameScan(
            "B", "anchor", "V", 0.2, 1.0, {"new": {"value": 0.2, "unit": "V"}}, 0
        ),
        FrameScan(
            "C", "new", "V", -0.3, 1.0, {"anchor": {"value": -0.3, "unit": "V"}}, 0
        ),
    )
    derived = derive_flux_frame(scans)
    assert derived.relative_direction("ambiguous", "new") is None
    assert derived.relative_direction("anchor", "new") == -1

    plan = plan_period_writeback({"ambiguous": 8.0, "anchor": 2.0}, derived)

    assert plan.periods == {"ambiguous": 10.0, "anchor": 1.0, "new": -1.0}
    assert plan.warnings == ()


def test_same_segment_recovers_a_negative_period_and_the_true_offset(
    coil_and_local: tuple[FrameScan, FrameScan],
) -> None:
    derived = derive_flux_frame(coil_and_local)

    assert derived.frame.offset == pytest.approx(0.4)
    assert tuple(derived.frame.devices) == ("coil", "local")
    assert derived.frame.devices["coil"].period == pytest.approx(-10.0)
    assert derived.frame.devices["local"].period == pytest.approx(1.0)
    assert derived.relative_direction("coil", "local") == -1
    assert derived.warnings == ()


def test_example_marking_b_as_a_new_segment_guesses_coil_positive(
    coil_and_local: tuple[FrameScan, FrameScan],
) -> None:
    a, b = coil_and_local
    derived = derive_flux_frame((a, replace(b, segment=1)))

    assert derived.frame.offset == pytest.approx(0.4)
    assert derived.frame.devices["coil"].period == pytest.approx(+10.0)
    assert derived.frame.devices["local"].period == pytest.approx(+1.0)
    assert derived.relative_direction("coil", "local") is None
    assert any(
        "direction" in warning and "coil" in warning for warning in derived.warnings
    )


def test_example_b_without_snapshot_contributes_a_period_not_an_equation(
    coil_and_local: tuple[FrameScan, FrameScan],
) -> None:
    a, b = coil_and_local
    derived = derive_flux_frame((a, replace(b, snapshot=None)))

    assert derived.frame.offset == pytest.approx(0.2)
    assert derived.frame.devices["coil"].period == pytest.approx(+10.0)
    assert derived.frame.devices["local"].period == pytest.approx(+1.0)
    assert derived.relative_direction("coil", "local") is None
    assert any(
        "'B'" in warning and "snapshot" in warning for warning in derived.warnings
    )
    assert any(
        "'coil'" in warning and "direction" in warning for warning in derived.warnings
    )


def test_example_no_snapshots_guesses_all_relative_signs_from_the_last_scan(
    coil_and_local: tuple[FrameScan, FrameScan],
) -> None:
    derived = derive_flux_frame(
        tuple(replace(scan, snapshot=None) for scan in coil_and_local)
    )

    assert derived.frame.offset == pytest.approx(0.4)
    assert derived.frame.devices["coil"].period == pytest.approx(+10.0)
    assert derived.frame.devices["local"].period == pytest.approx(+1.0)
    assert derived.relative_direction("coil", "local") is None
    assert any(
        "snapshot" in warning.lower()
        and "guess" in warning.lower()
        and "'coil'" in warning
        and "'local'" in warning
        for warning in derived.warnings
    )


def test_recorded_snapshot_missing_a_participating_device_assumes_zero(
    coil_and_local: tuple[FrameScan, FrameScan],
) -> None:
    a, b = coil_and_local
    derived = derive_flux_frame((replace(a, snapshot={}), b))

    assert derived.frame.offset == pytest.approx(0.4)
    assert derived.relative_direction("coil", "local") == 1
    (warning,) = derived.warnings
    assert "'A'" in warning
    assert "'local'" in warning
    assert "zero" in warning


@pytest.mark.parametrize("unknown", ["native", "a.u.", " ", "", None])
def test_frame_keeps_recorded_unit_from_scan_or_used_snapshot(
    coil_and_local: tuple[FrameScan, FrameScan], unknown: str | None
) -> None:
    a, b = coil_and_local
    derived = derive_flux_frame(
        (
            replace(
                a,
                unit=unknown,
                snapshot={"local": {"value": 0.2, "unit": unknown or ""}},
            ),
            replace(b, snapshot={"coil": {"value": 0.0, "unit": "A"}}),
        )
    )

    assert derived.frame.devices["coil"].unit == "A"
    assert derived.frame.devices["local"].unit == "V"
    assert derived.relative_direction("coil", "local") == -1
    assert derived.warnings == ()


@pytest.mark.parametrize("via_snapshot", [True, False])
def test_frame_rejects_incompatible_recorded_units(
    coil_and_local: tuple[FrameScan, FrameScan], via_snapshot: bool
) -> None:
    a, b = coil_and_local
    a = replace(a, unit="A")
    if via_snapshot:
        scans = (a, replace(b, snapshot={"coil": {"value": 0.0, "unit": "V"}}))
    else:
        scans = (
            a,
            replace(b, snapshot=None),
            replace(a, name="C", unit="V", snapshot=None),
        )

    with pytest.raises(ValueError, match="coil.*(?:'A'.*'V'|'V'.*'A')"):
        derive_flux_frame(scans)


def test_frame_defaults_to_native_and_ignores_unused_snapshot_values_and_units(
    coil_and_local: tuple[FrameScan, FrameScan],
) -> None:
    a, b = coil_and_local
    a = replace(
        a,
        unit="a.u.",
        snapshot={
            "local": {"value": 0.2, "unit": "V"},
            "coil": {"value": 9.0, "unit": "V"},
            "unused": {"value": float("nan"), "unit": "V"},
        },
    )
    b = replace(b, snapshot={"coil": {"value": 0.0, "unit": "native"}})
    derived = derive_flux_frame((a, b))

    assert tuple(derived.frame.devices) == ("coil", "local")
    assert derived.frame.devices["coil"].unit == "native"
    assert derived.frame.offset == pytest.approx(0.4)
    assert derived.relative_direction("coil", "local") == -1
    assert derived.warnings == ()


@pytest.mark.parametrize("marked", [True, False])
def test_flux_jump_changes_the_offset_without_inventing_direction_evidence(
    coil_and_local: tuple[FrameScan, FrameScan], marked: bool
) -> None:
    a, b = coil_and_local
    after_jump = replace(b, name="C", half=0.35, segment=int(marked))
    derived = derive_flux_frame((a, b, after_jump))

    assert derived.frame.offset == pytest.approx(0.15)
    assert derived.frame.devices["local"].period == pytest.approx(+1.0)
    if marked:
        assert derived.frame.devices["coil"].period == pytest.approx(-10.0)
        assert derived.relative_direction("local", "coil") == -1
        assert derived.warnings == ()
    else:
        assert derived.frame.devices["coil"].period == pytest.approx(+10.0)
        assert derived.relative_direction("local", "coil") is None
        assert any(
            "guess" in warning.lower() and "'coil'" in warning and "'local'" in warning
            for warning in derived.warnings
        )


def test_one_device_warns_about_an_unmarked_flux_jump() -> None:
    first = FrameScan("A", "coil", "A", 0.002, 0.01, None, 0)
    last = replace(first, name="B", half=0.0035)
    derived = derive_flux_frame((first, last))

    assert derived.frame.offset == pytest.approx(0.15)
    assert derived.frame.devices["coil"].period == pytest.approx(0.01)
    (warning,) = derived.warnings
    assert "flux jump" in warning.lower()
    assert "direction" not in warning.lower()


def test_period_magnitudes_are_averaged_and_offsets_compare_across_wrap() -> None:
    first = FrameScan("A", "coil", "A", 0.0048, -0.008, None, 0)
    last = replace(first, name="B", half=0.0053, period=0.012)
    derived = derive_flux_frame((first, last))

    assert derived.frame.offset == pytest.approx(0.03)
    assert derived.frame.devices["coil"].period == pytest.approx(-0.01)
    assert derived.warnings == ()


def test_offsets_must_agree_with_every_other_offset_in_their_segment() -> None:
    center = FrameScan("A", "coil", "A", 0.5, 1.0, None, 0)
    above = replace(center, name="B", half=0.46)
    below = replace(center, name="C", half=0.54)
    derived = derive_flux_frame((center, above, below))

    assert any("flux jump" in warning.lower() for warning in derived.warnings)


@pytest.mark.parametrize("relative_sign", [1, -1])
def test_pair_can_be_solved_when_both_individual_signs_are_ambiguous(
    relative_sign: int,
) -> None:
    a = FrameScan(
        "A",
        "a",
        "V",
        0.2,
        1.0,
        {
            "b": {"value": 0.1, "unit": "V"},
            "c": {"value": 0.0, "unit": "V"},
        },
        0,
    )
    b = FrameScan(
        "B",
        "b",
        "V",
        0.0,
        1.0,
        {
            "a": {"value": 0.2, "unit": "V"},
            "c": {"value": relative_sign * 0.1, "unit": "V"},
        },
        0,
    )
    c = FrameScan(
        "C",
        "c",
        "V",
        0.05,
        1.0,
        {
            "a": {"value": 0.1, "unit": "V"},
            "b": {"value": 0.0, "unit": "V"},
        },
        1,
    )
    derived = derive_flux_frame((a, b, c))

    # If b and c have opposite signs, the tie goes to the earlier device b.
    assert derived.frame.offset == pytest.approx(0.35 if relative_sign == 1 else 0.45)
    assert derived.frame.devices["b"].period > 0
    assert derived.frame.devices["c"].period == pytest.approx(relative_sign)
    assert derived.relative_direction("b", "c") == relative_sign
    assert derived.relative_direction("a", "b") is None
    assert derived.relative_direction("a", "c") is None
    direction_warnings = " ".join(derived.warnings)
    assert "direction" in direction_warnings
    assert "'b'" in direction_warnings
    assert "'c'" in direction_warnings
