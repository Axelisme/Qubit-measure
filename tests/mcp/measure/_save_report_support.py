"""Native Save report builders for recording analysis collaborators."""

from collections.abc import Sequence

from zcu_tools.mcp.measure.raw_save import SaveArtifact, SaveOutput, SaveReport


def analysis_report(pane: str, names: Sequence[str] = ()) -> SaveReport:
    """Build one saved artifact named pane: its JSON, then every named PNG."""
    paths = [f"/actual/{pane}/results.json", *(f"/actual/{name}.png" for name in names)]
    files = [SaveOutput(path, "saved") for path in paths]
    return SaveReport("run-a", {pane: SaveArtifact("Saved", files)})
