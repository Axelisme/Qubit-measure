"""Onetone spectroscopy across the shared coil, with one native picker per Q.

Recipe n → df Expts; flux_n → flux Expts.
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

from zcu_lab.recipes.mux_flux_helpers import (
    MuxFluxReport,
    MuxFluxToneReport,
    MuxOnetoneFluxInputs,
    mux_flux_analysis_updates,
)
from zcu_lab.recipes.mux_helpers import ToneRangeInputs
from zcu_lab.v2.support.measure.mux_results import MuxFluxPickSummary


class MuxOnetoneFluxGlobalInputs(MuxOnetoneFluxInputs):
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
    "mux_onetone_flux_global",
    description="Map mux onetone spectra over global DC flux, pick each Q, ask before selected writeback, then Save.",
)
async def mux_onetone_flux_global(
    session: RecipeSession, inputs: MuxOnetoneFluxGlobalInputs
) -> MuxFluxReport:
    """Onetone spectroscopy across the shared coil, with one native picker per Q.

    Open captures Form sources; omitted inputs keep values and null clears them.
    Overrides run last. Only participant drive/sweep settings are required;
    readout identities remain required for every tone.
    n sets shared frequency Expts; flux_n sets DC Expts (zipped for local lines).
    Picker flux_half/flux_integer maps seed native DC lines by captured Q name.
    Analyze each participant in acquisition order, ask, then accept selected items.
    Save raw and completed artifacts after Run, including expected fit failures.
    Operation errors propagate without rolling back earlier edits or saves.
    """
    tab = session.open_tab(
        "mux/onetone_flux_global",
        target={"mux": inputs.target},
        reuse=inputs.reuse_tab_id,
    )
    tab.set("participants", inputs.participants)
    if isinstance(inputs.df, ToneRangeInputs):
        tab.set("df.start", inputs.df.start)
        tab.set("df.stop", inputs.df.stop)
    elif inputs.df is None:
        tab.set("df.start", None)
        tab.set("df.stop", None)
    tab.set("df.n", inputs.n)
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
            analysis = await tab.analyze(
                "primary", result=MuxFluxPickSummary, interactive=True, updates=update
            )
            if analysis.result is None:
                return MuxFluxReport(tones=tones, analysis_failure=analysis.reason)

            decision = await tab.ask_writeback()
            applied = False
            if decision.accepted:
                receipt = tab.accept_writeback(decision.selections)
                receipt.raise_for_error()
                applied = bool(receipt.items)

            picked = analysis.result
            tones.append(
                MuxFluxToneReport(
                    index=picked.tone,
                    name=picked.qubit,
                    flux_half=report_number(picked.flx_half),
                    flux_integer=report_number(picked.flx_int),
                    flux_period=report_number(picked.flx_period),
                    writeback_applied=applied,
                )
            )
        return MuxFluxReport(tones=tones)


DEFINITION = mux_onetone_flux_global
