"""Twotone spectroscopy across the shared coil, then find each Q's flux lines.

Recipe n → expts; flux_n → flux Expts.
"""

from pydantic import Field
from zcu_tools.mcp.measure.recipe_api import (
    KEEP,
    Keep,
    Overrides,
    RecipeSession,
    ReuseTabId,
    SingleTarget,
    recipe,
    report_number,
)
from zcu_tools.mcp.measure.recipe_contracts import (
    MissingParameter,
    RecipeNeedsParameters,
)

from zcu_lab.recipes.mux_flux_helpers import (
    MuxFluxReport,
    MuxFluxToneReport,
    MuxTwotoneFluxInputs,
    mux_flux_analysis_updates,
)
from zcu_lab.recipes.mux_helpers import ToneRangeInputs
from zcu_lab.v2.support.flux_alignment import MuxFluxLines


class MuxTwotoneFluxGlobalInputs(MuxTwotoneFluxInputs):
    """One native coil range shared by all participants.

    flux uses the captured group source; omission keeps Form bounds; null clears them.
    flux_n is the common positive DC point count.
    """

    target: SingleTarget
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    flux: ToneRangeInputs | None | Keep = Field(
        default=KEEP,
        description="Sets DC bias › Start and Stop in Flux unit on the common source.",
    )


@recipe(
    "mux_twotone_flux_global",
    description="Map mux twotone spectra over global DC flux, find each Q's half and integer flux, ask before selected writeback, then Save.",
)
async def mux_twotone_flux_global(
    session: RecipeSession, inputs: MuxTwotoneFluxGlobalInputs
) -> MuxFluxReport:
    """Twotone spectroscopy across the shared coil, then find each Q's flux lines.

    Open captures Form sources; omitted inputs keep values and null clears them.
    Overrides run last. Only participant drive/sweep settings are required;
    readout identities remain required for every tone.
    n sets shared frequency Expts; flux_n sets DC Expts (zipped for local lines).
    flux_half/flux_integer guess native DC lines by captured Q name.
    Analyze each participant in acquisition order, ask, then accept selected items.
    A Q without both lines reports alignment_failure and is not asked about.
    Save raw and completed artifacts after Run, including expected fit failures.
    Operation errors propagate without rolling back earlier edits or saves.
    """
    tab = session.open_tab(
        "mux/twotone_flux_global",
        target={"mux": inputs.target},
        reuse=inputs.reuse_tab_id,
    )
    tab.set("participants", inputs.participants)
    if not isinstance(inputs.sweeps, Keep):
        input_tones = tab.read("tones").value
        if not isinstance(input_tones, list):
            raise RecipeNeedsParameters(
                (MissingParameter("tones", "Full tone list is unavailable."),)
            )
        if inputs.sweeps is not None and len(inputs.sweeps) != len(input_tones):
            raise RecipeNeedsParameters(
                (
                    MissingParameter(
                        "sweeps",
                        f"Expected {len(input_tones)} ranges in original tone order; missing indices {list(range(len(inputs.sweeps), len(input_tones)))}; extra indices {list(range(len(input_tones), len(inputs.sweeps)))}.",
                    ),
                )
            )
        for index in range(len(input_tones)):
            tab.set(
                f"tones.{index}.freq",
                None if inputs.sweeps is None else inputs.sweeps[index],
            )
    tab.set("expts", inputs.n)
    if isinstance(inputs.flux, ToneRangeInputs):
        tab.set("flux.start", inputs.flux.start)
        tab.set("flux.stop", inputs.flux.stop)
    elif inputs.flux is None:
        tab.set("flux.start", None)
        tab.set("flux.stop", None)
    tab.set("flux.n", inputs.flux_n)
    tab.set("flux_unit", inputs.flux_unit)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    updates = mux_flux_analysis_updates(tab, inputs)

    await tab.run()
    tones: list[MuxFluxToneReport] = []
    with tab.save_on_exit():
        for update in updates:
            analysis = await tab.analyze("primary", result=MuxFluxLines, updates=update)
            found = analysis.result
            if found is None:
                return MuxFluxReport(tones=tones, analysis_failure=analysis.reason)
            if found.lines is None:
                tones.append(
                    MuxFluxToneReport(
                        index=found.tone,
                        name=found.qubit,
                        flux_half=None,
                        flux_integer=None,
                        flux_period=None,
                        alignment_failure=found.failure,
                    )
                )
                continue

            decision = await tab.ask_writeback()
            applied = False
            if decision.accepted:
                receipt = tab.accept_writeback(decision.selections)
                receipt.raise_for_error()
                applied = bool(receipt.items)

            tones.append(
                MuxFluxToneReport(
                    index=found.tone,
                    name=found.qubit,
                    flux_half=report_number(found.lines.flux_half),
                    flux_integer=report_number(found.lines.flux_int),
                    flux_period=report_number(found.lines.flux_period),
                    writeback_applied=applied,
                )
            )
        return MuxFluxReport(tones=tones)


DEFINITION = mux_twotone_flux_global
