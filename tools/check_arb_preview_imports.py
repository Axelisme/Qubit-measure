"""Import-linter contract for the private Arb preview's Matplotlib boundary."""

from typing import override

from grimp import ImportGraph
from importlinter.application import output
from importlinter.domain.contract import Contract, ContractCheck

_UI = "zcu_tools.gui.session.ui"
_RENDERER = f"{_UI}._arb_preview_render"
_SOURCES = {f"{_UI}.arb_waveform_dialog", f"{_UI}._arb_preview_widget", _RENDERER}
# Grimp retains only the root name for external packages. Use the recorded
# import statements to admit precisely the two imports needed by Agg drawing.
_AGG_IMPORTS = {
    "from matplotlib.backends.backend_agg import FigureCanvasAgg",
    "from matplotlib.figure import Figure",
}


class ArbPreviewImportsContract(Contract):
    """Allow only the detached renderer to reach Matplotlib from Arb preview."""

    type_name = "arb-preview-imports"

    @override
    def check(self, graph: ImportGraph, verbose: bool) -> ContractCheck:
        required = _SOURCES | {"matplotlib"}
        violations = [
            f"Missing module {module}" for module in sorted(required - graph.modules)
        ]
        if not violations:
            for importer in sorted(
                graph.find_modules_that_directly_import("matplotlib")
            ):
                if not any(
                    source == importer or graph.chain_exists(source, importer)
                    for source in _SOURCES
                ):
                    continue
                for detail in graph.get_import_details(
                    importer=importer, imported="matplotlib"
                ):
                    statement = detail["line_contents"].partition("#")[0].strip()
                    if importer != _RENDERER or statement not in _AGG_IMPORTS:
                        violations.append(
                            f"{importer}:{detail['line_number']}: {statement}"
                        )
        return ContractCheck(
            kept=not violations, metadata={"diagnostic": "\n".join(violations)}
        )

    @override
    def render_broken_contract(self, check: ContractCheck) -> None:
        output.print(check.metadata["diagnostic"])
