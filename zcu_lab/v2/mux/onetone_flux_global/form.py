"""Captured mux onetone and global DC form defaults."""

from functools import partial

from pydantic import JsonValue
from zcu_tools.cfg_model import Range, Slot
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
)

from .core import OnetoneFluxGlobalCfg


def _initial_values(
    env: FormEnv, defaults: dict[str, JsonValue], *, names: tuple[str, ...]
) -> dict[str, JsonValue]:
    group = require_mux_group(env.parameters)
    seeds = [captured_flux_seed(env, name, group.flux_dev) for name in names]
    units = {seed.unit for seed in seeds if seed.unit is not None}
    if len(units) > 1:
        raise ValueError("Mux flux devices must share one native unit")
    start, stop = global_flux_interval(
        [None if seed.points is None else seed.points.integer for seed in seeds],
        [None if seed.points is None else seed.points.half for seed in seeds],
    )
    defaults.update(
        {
            "flux_dev": group.flux_dev,
            "flux_unit": next(iter(units)) if units else None,
            "flux": {"kind": "linrange", "start": start, "stop": stop, "n": 101},
        }
    )
    return defaults


def make_form(ctx: FormContext) -> Form[OnetoneFluxGlobalCfg]:
    """Capture full tone identities, ringup readout and a shared coil sweep.

    ctx supplies fixed Open/Reset group, aliases, library and device values.
    Seed global DC bounds from the union of all captured Q half/integer ranges;
    missing calibration leaves endpoints blank, invalid sources raise. df starts
    at -1..1 nominal MHz with 101 points. Participants selects acquisition order,
    not the tone picker. Candidates stay editable and are not calibrations.
    """
    names = captured_mux_names(ctx)
    participants = captured_mux_participants(ctx, names)
    readout = mux_readout_initial(ctx, wait_for_ringup=True)
    return Form(
        OnetoneFluxGlobalCfg,
        tree={
            "reset": Slot("$mux.module.reset"),
            "readout": readout,
            "tones": [{"name": name} for name in names],
            "flux": Range(None, None, expts=101),
            "df": Range(-1.0, 1.0, expts=101),
            "participants": list(participants),
            "settle": 0.1,
            "reps": 1000,
            "rounds": 10,
            "relax_delay": 1.0,
        },
        initial_values=partial(_initial_values, names=tuple(names)),
        fixed_elements=(
            FixedElements(("tones",), "name", ("participants",)),
            READOUT_ELEMENTS,
        ),
    )
