"""Shared two-qubit selected writes and report conventions.

Analyze into the owner's named type. Forward its fit quality and reasons
unchanged, and pass each scalar through recipe_api.report_number. Leave base
fit_quality null when there is no primary fit; forward per-fit diagnostics
beside the corresponding estimates. Do not infer a fit or add a threshold.
"""

from zcu_tools.mcp.measure.recipe_api import RecipeTab, WritebackAnswer


def apply_selected_writeback(tab: RecipeTab, decision: WritebackAnswer) -> bool:
    """Apply only the answered selection from this tab's latest writeback ask.

    Skip leaves calibration unchanged. Raise on a failed receipt without
    retrying. Return true only if the completed receipt confirms a write.
    """
    if not decision.accepted:
        return False
    receipt = tab.accept_writeback(decision.selections)
    receipt.raise_for_error()
    return bool(receipt.items)
