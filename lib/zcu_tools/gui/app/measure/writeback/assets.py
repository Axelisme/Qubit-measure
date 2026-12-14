"""Lower and preview arb asset proposals."""

from zcu_tools.gui.session.types import DocumentSetCapture
from zcu_tools.resources.entry import writeback as concrete
from zcu_tools.resources.waveform_assets import (
    ArbAssetUpdateStatus,
    arb_sample_summary,
)

from .contracts import ArbAssetSummary, ArbAssetValues
from .items import ArbAssetWriteback


def concrete_arb_asset(item: ArbAssetWriteback) -> concrete.ArbAssetWriteback:
    """Lower the proposed asset key and samples to an entry writeback item."""
    return concrete.ArbAssetWriteback(item.target_name, item.samples)


def arb_asset_current(
    item: ArbAssetWriteback, current: DocumentSetCapture
) -> ArbAssetUpdateStatus:
    """Compare samples in the current entry without modifying its asset files."""
    return concrete.arb_asset_update_status(
        current.capture_storage().database_path, concrete_arb_asset(item)
    )


def proposed_arb_summary(item: ArbAssetWriteback) -> ArbAssetSummary:
    """Summarize the proposal's own samples without inspecting any destination."""
    samples = item.samples
    return ArbAssetSummary(**arb_sample_summary(samples), peak_abs=samples.peak_abs)


def preview_arb_asset(
    item: ArbAssetWriteback, path: str, current: DocumentSetCapture | None
) -> ArbAssetValues:
    """Return preview facts for path, using None for status without an open entry."""
    status = None if current is None else arb_asset_current(item, current)
    return ArbAssetValues(
        actual_path=path,
        current=status,
        proposed=proposed_arb_summary(item),
        unit=None,
        warning=(
            f"Apply will fail: arb asset {item.target_name!r} has different samples."
            if status == "different"
            else None
        ),
    )
