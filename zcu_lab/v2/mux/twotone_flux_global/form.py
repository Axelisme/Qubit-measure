"""Captured mux twotone and global DC form defaults."""

from functools import partial

from pydantic import JsonValue
from zcu_tools.cfg_model import Expr, FormNode, Hidden, Range, Slot, Template
from zcu_tools.gui.form import FormEnv
from zcu_tools.gui.form_adapter import FixedElements, Form, FormContext

from zcu_lab.v2.support.measure.flux_defaults import captured_flux_seed
from zcu_lab.v2.support.measure.mux_bindings import require_mux_group
from zcu_lab.v2.support.measure.mux_flux_forms import global_flux_interval
from zcu_lab.v2.support.measure.mux_forms import (
    READOUT_ELEMENTS,
    captured_mux_names,
    captured_mux_participants,
    mux_readout_initial,
    mux_tone_initials,
)

from .core import TwotoneFluxGlobalCfg


def make_form(ctx: FormContext) -> Form[TwotoneFluxGlobalCfg]:
    """Capture full tone drives/ranges, shared coil scan and readout defaults.

    ctx supplies group identities and calibration at Open/Reset. One tone picker
    edits original positions; participants alone selects acquisition order.
    Missing calibration leaves required bounds blank. The coil uses the union
    of actual half/integer intervals in its native unit. Invalid group mappings,
    unavailable DC infos and invalid calibration contributors raise. Refresh
    retains input; Reset captures sources again.
    """
    names = captured_mux_names(ctx)
    participants = captured_mux_participants(ctx, names)
    tones: list[dict[str, FormNode]] = [
        {
            "name": name,
            "drive": Template(
                "qub_probe",
                bindings={"qubit": name},
                # Run supplies this independent frequency scan.
                set={"freq": Hidden(0.0), "gain": 0.1, "waveform.length": 1.0},
            ),
            "freq": {
                "start": Expr(f"{name}.freq - 1.5 * {name}.kappa"),
                "stop": Expr(f"{name}.freq + 1.5 * {name}.kappa"),
            },
        }
        for name in names
    ]
    return Form(
        TwotoneFluxGlobalCfg,
        tree={
            "reset": Slot("$mux.module.reset"),
            "readout": mux_readout_initial(ctx),
            "tones": mux_tone_initials(tones, participants, fields=("drive", "freq")),
            "flux": Range(None, None, expts=101),
            "expts": 301,
            "participants": [index for index in participants],
            "settle": 0.1,
            "reps": 1000,
            "rounds": 10,
            "relax_delay": 1.0,
        },
        initial_values=partial(global_flux_initial_values, names=names),
        fixed_elements=(
            FixedElements(("tones",), "name", ("participants",)),
            READOUT_ELEMENTS,
        ),
    )


def global_flux_initial_values(
    env: FormEnv, defaults: dict[str, JsonValue], *, names: tuple[str, ...]
) -> dict[str, JsonValue]:
    """Seed the shared coil, native unit and union of captured Q intervals.

    env contains detached group parameters and DC infos; names retains the full
    captured Q order. defaults is the fresh declared raw input; update its DC
    fields in place and return the complete initial input.
    Missing calibration leaves both bounds blank. Invalid
    device names, unavailable DC infos or invalid contributors raise without I/O.
    """
    group = require_mux_group(env.parameters)
    seeds = [captured_flux_seed(env, name, group.flux_dev) for name in names]
    start, stop = global_flux_interval(
        [None if seed.points is None else seed.points.integer for seed in seeds],
        [None if seed.points is None else seed.points.half for seed in seeds],
    )
    defaults.update(
        {
            "flux_dev": group.flux_dev,
            "flux_unit": seeds[0].unit,
            "flux": {"kind": "linrange", "start": start, "stop": stop, "n": 101},
        }
    )
    return defaults
