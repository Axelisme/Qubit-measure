"""Captured mux twotone drives, frequency ranges and zipped local DC inputs."""

from typing import Any

from zcu_tools.cfg_model import Expr, FormNode, Hidden, Slot, Template
from zcu_tools.gui.form import FormEnv
from zcu_tools.gui.form_adapter import FixedElements, Form, FormContext

from zcu_lab.v2.support.measure.flux_defaults import (
    captured_flux_seed,
    captured_qubit,
    flux_bounds,
)
from zcu_lab.v2.support.measure.mux_forms import (
    READOUT_ELEMENTS,
    captured_mux_names,
    captured_mux_participants,
    mux_readout_initial,
    mux_tone_initials,
)

from .core import TwotoneFluxLocalCfg


def make_form(ctx: FormContext) -> Form[TwotoneFluxLocalCfg]:
    """Build a single full tone list with drives, MHz ranges and local DC ranges.

    ctx supplies the Open/Reset mux identities and calibration capture. Selected
    tones start with probe templates and frequency expressions; other tones'
    nullable drive/range fields start disabled but remain editable. The factory
    adds each captured local device, its projected DC bounds and common unit.
    Missing calibration leaves required bounds blank. Invalid captured sources
    and inconsistent native units raise; no live device reads occur.
    """
    names = captured_mux_names(ctx)
    participants = captured_mux_participants(ctx, names)
    tones: list[dict[str, FormNode]] = [
        {
            "name": name,
            "drive": Template(
                "qub_probe",
                bindings={"qubit": name},
                set={"freq": Hidden(0.0), "gain": 0.1, "waveform.length": 1.0},
            ),
            "freq": {
                "start": Expr(f"{name}.freq - 1.5 * {name}.kappa"),
                "stop": Expr(f"{name}.freq + 1.5 * {name}.kappa"),
            },
            "flux": {"start": None, "stop": None},
        }
        for name in names
    ]

    def initial_values(env: FormEnv, defaults: dict[str, Any]) -> dict[str, Any]:
        """Add captured DC values to fresh declared raw input, preserving drive seeds."""
        seeds = [
            captured_flux_seed(env, name, captured_qubit(env, name).flux_dev)
            for name in names
        ]
        units = {seed.unit for seed in seeds if seed.unit is not None}
        if len(units) > 1:
            raise ValueError(
                f"Mux flux devices must share one native unit: {[(seed.device, seed.unit) for seed in seeds]!r}"
            )
        for index, (tone, seed) in enumerate(
            zip(defaults["tones"], seeds, strict=True)
        ):
            start, stop = flux_bounds(seed.points, 0.1)
            tone["flux_dev"] = seed.device
            tone["flux"] = (
                {"start": start, "stop": stop} if index in participants else None
            )
        defaults["flux_unit"] = next(iter(units)) if units else None
        return defaults

    return Form(
        TwotoneFluxLocalCfg,
        tree={
            "reset": Slot("$mux.module.reset"),
            "readout": mux_readout_initial(ctx),
            "tones": mux_tone_initials(
                tones, participants, fields=("drive", "freq", "flux")
            ),
            "flux_expts": 101,
            "expts": 301,
            "participants": list[FormNode](participants),
            "settle": 0.1,
            "reps": 1000,
            "rounds": 10,
            "relax_delay": 1.0,
        },
        initial_values=initial_values,
        fixed_elements=(
            FixedElements(("tones",), "name", ("participants",)),
            READOUT_ELEMENTS,
        ),
    )
