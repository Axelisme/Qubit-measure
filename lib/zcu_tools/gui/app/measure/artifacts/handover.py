"""What an adapter hands over at Save; all paths, formats and writes stay outside."""

from typing import Literal, Protocol

from zcu_tools.experiment import PreparedRunData
from zcu_tools.experiment.artifacts import AnalysisDocument


class ArtifactHandover(Protocol):
    """Content producers called synchronously on the GUI owner thread during Save.

    Results are opaque to the framework. Producers may validate their own types,
    but must not read live context, select paths/formats, write files, encode
    figures or mutate result arrays. Figures come from committed pane plots.
    """

    def prepare_data(self, result: object, *, comment: str) -> PreparedRunData:
        """Return result's arrays and cfg ready to write, with the raw annotation.

        result is the exact committed run handle. A raised exception fails the data
        files without blocking figures or analysis. Missing cfg must not be filled
        from current Form input. No I/O or acquisition metadata capture occurs.
        """
        ...

    def analysis_document(
        self,
        result: object,
        parameters: object | None,
        *,
        pane: Literal["analysis", "post_analysis"],
    ) -> AnalysisDocument:
        """Return the pane's committed summary and historical inputs as finite JSON.

        result is its committed output and parameters is the input instance used for
        that output, never an edited draft. Invalid content raises TypeError or
        ValueError and fails that file only. No live-context lookup or I/O occurs.
        """
        ...
