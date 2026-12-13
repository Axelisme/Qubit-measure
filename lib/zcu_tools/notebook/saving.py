"""Saved notebook run handles over the shared artifact persistence contract."""

from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Generic, TypeVar
from uuid import uuid4

from matplotlib.figure import Figure
from pydantic import TypeAdapter

from zcu_tools.cfg_model import ConfigBase, ModuleSpec, WaveformSpec
from zcu_tools.experiment import (
    AcquisitionEvidence,
    AxesSpec,
    GroupedAxesSpec,
    RunRecord,
)
from zcu_tools.experiment.artifacts import (
    AnalysisDocument,
    AnalysisItem,
    ArtifactRef,
    DataItem,
    FigureItem,
    SaveArtifact,
    SaveReport,
    save_artifacts,
)
from zcu_tools.experiment.metadata import (
    ParameterSnapshot,
    RunMetadata,
    RunSnapshot,
    has_native_metadata,
)
from zcu_tools.format_version import YamlMap
from zcu_tools.resources.entry import (
    AcquiredPayload,
    ArtifactKey,
    BoundDocumentWritebackTarget,
    DocumentSet,
    JsonObject,
    JsonValue,
    LedgerEvent,
    ModuleWriteback,
    ParameterWriteback,
    RecordWriteback,
    SaveContext,
    SaveLayout,
    WaveformWriteback,
    WritebackEvidence,
    WritebackItem,
    apply_writeback,
    capture_storage,
    parameter_content,
    resolve_path,
    snapshot,
)
from zcu_tools.resources.entry.alias_table import AliasTable

CfgT = TypeVar("CfgT", bound=ConfigBase)
ResultT = TypeVar("ResultT")

type ParameterWrites = Mapping[
    str, JsonValue | complex | tuple[JsonValue | complex, YamlMap]
]
"""Concrete parameter paths to values, optionally paired with replacement metadata."""


class PartialSaveError(Exception, Generic[CfgT, ResultT]):
    """A latest-call output failure with its original SavedRun and report.

    run retains the captured context, naming callback and content for an explicit
    subsequent save. report lists this call's successes/failures. There is no
    automatic retry. Ledger failures propagate separately as their original error.
    """

    def __init__(self, run: "SavedRun[CfgT, ResultT]", report: SaveReport) -> None:
        self.run = run
        self.report = report
        super().__init__(f"Some outputs failed for run {report.run_id}")


class SavedRun(Generic[CfgT, ResultT]):
    """Captured notebook content and evidence for explicitly repeated saves.

    Obtain this handle from NotebookExperiment.save_run. Its adapter verifies
    source identity before constructing it; there is no historical-source
    guessing. Saving does not recapture context, acquisition time or completion.
    """

    def __init__(
        self,
        point: DocumentSet,
        *,
        source: RunRecord[CfgT, ResultT],
        cfg: CfgT,
        spec: AxesSpec[ResultT, CfgT] | GroupedAxesSpec[ResultT, CfgT],
        acquisition: AcquisitionEvidence,
        aliases: Mapping[str, str] | None = None,
    ) -> None:
        """Capture adapter-validated source/spec/evidence and this view's context.

        Adapter-internal construction: source is its current successful record
        and acquisition is acquisition_for(source). cfg is the adapter's pre-Run
        configuration. spec is the core's declared persistence mapping. point
        supplies the destination's committed documents.
        spec.save_stem receives SaveContext on every save and returns the exact stem.
        The default joins dotted spec.tag, resolved names (if any), and full run_id.
        Invalid stems raise ValueError; callback failures propagate.
        Capture committed parameters and library Specs. Apply aliases (alias to
        concrete name) over the destination table for this run only, preserving
        authored links. Missing alias files are empty. Invalid tables, overrides
        and resolution errors raise before any output or event.
        Do not create run folders or append events until save. Invalid
        source/spec becomes failed data outputs; bound storage errors propagate.
        """
        self._save_stem = spec.save_stem
        self._source = source
        self._storage = capture_storage(point.parameters)
        self._point = point
        # ADR-0063: record committed destination documents alongside acquisition evidence.
        alias_table = AliasTable(point.aliases.table.aliases)
        if aliases is not None:
            for alias, component in aliases.items():
                alias_table = alias_table.with_override(alias, component)
        parameter_snapshot = ParameterSnapshot.model_validate(
            {
                "point": parameter_content(point.parameters),
                "library": point.library.snapshot().content(),
                "aliases": alias_table.aliases,
            }
        )
        metadata = RunMetadata(
            run_id=acquisition.run_id,
            experiment=spec.tag,
            started_at=acquisition.started_at.isoformat(),
            finished_at=acquisition.finished_at.isoformat(),
            completion=acquisition.completion,
            snapshot=RunSnapshot(
                entry_name=self._storage.entry_name,
                point=self._storage.point,
                roles=alias_table.names(parameter_snapshot.point),
            ),
            provenance=deepcopy(acquisition.provenance),
            parameter_snapshot=parameter_snapshot,
            device_snapshot=deepcopy(acquisition.device_snapshot),
        )
        self._record = replace(
            source, cfg=cfg, metadata=metadata.model_dump(mode="json")
        )
        self._data = DataItem.from_run(
            ArtifactKey("run", "measurement_data", "data"),
            self._record,
            spec=spec,
            comment="",
        )
        self._figures: dict[str, Figure] = {}
        self._analysis: tuple[AnalysisDocument, ...] = ()
        self._report = SaveReport(acquisition.run_id, ())
        self._acquired = False
        self._acquired_at = acquisition.finished_at.isoformat()

    @property
    def _metadata(self) -> RunMetadata:
        metadata = self._record.metadata
        if not has_native_metadata(metadata):
            raise ValueError("SavedRun requires record metadata")
        return RunMetadata.model_validate(metadata)

    @property
    def run_id(self) -> str:
        """Return the acquisition's immutable run identity."""
        return self._metadata.run_id

    @property
    def paths(self) -> tuple[Path, ...]:
        """Return successful destinations from the latest report only."""
        return tuple(
            item.output.path for item in self._report.outputs if item.status == "saved"
        )

    @property
    def report(self) -> SaveReport:
        """Return this handle's latest output report; no ledger receipt is stored."""
        return self._report

    def save(
        self,
        *,
        figures: Mapping[str, Figure] | None = None,
        analysis: tuple[AnalysisDocument, ...] | None = None,
        comment: str | None = None,
    ) -> SaveReport:
        """Rewrite data and retained/supplied files under the same run identity.

        Named figures become run PNGs plus copies in the bound scope's figures/.
        Global copies go to entry/figures; point copies go to points/<point>/figures.
        Each analysis document becomes analysis/<pane>.json. Pass typed content to the shared saver;
        encoding failures affect that member only, not data or other files.
        None preserves retained content/comment;
        empty mapping/tuple clears that set. comment is raw user text.
        Labber files use the host's current local date; run identity and
        acquisition timestamps stay unchanged.
        Append acquired once before the first save and saved once per call.
        PartialSaveError retains this same handle and the latest report.
        Ledger errors propagate directly; do not retry, roll back or recapture.
        """
        if comment is not None:
            comment = TypeAdapter(str).validate_python(comment, strict=True)
            self._data = self._data.with_comment(comment)
        if figures is not None:
            self._figures = dict(figures)
        if analysis is not None:
            self._analysis = tuple(analysis)
        artifacts = self._artifacts()
        if not self._acquired:
            self._storage.ledger.append(
                LedgerEvent(
                    id=str(uuid4()),
                    kind="acquired",
                    at=self._acquired_at,
                    origin="notebook",
                    payload=AcquiredPayload(
                        run_id=self.run_id,
                        experiment=self._metadata.experiment,
                        point=self._metadata.snapshot.point,
                        roles=dict(self._metadata.snapshot.roles),
                    ),
                )
            )
            self._acquired = True
        saved_at = datetime.now(UTC).astimezone()
        stem = self._save_stem(
            SaveContext(
                name=self._metadata.experiment,
                run_id=self.run_id,
                point=self._metadata.snapshot.point,
                roles=self._metadata.snapshot.roles,
                cfg=(
                    None
                    if self._record.cfg is None
                    else self._record.cfg.model_dump(mode="json")
                ),
                saved_at=saved_at,
            )
        )
        layout = SaveLayout(
            result_path=self._storage.result_path,
            database_path=self._storage.database_path,
            stem=stem,
            point=self._storage.point,
            saved_at=saved_at,
        )
        self._report = save_artifacts(
            artifacts,
            layout=layout,
            record=self._record,
            ledger=self._storage.ledger,
            origin="notebook",
        )
        if any(item.status == "failed" for item in self._report.outputs):
            raise PartialSaveError(self, self._report)
        return self._report

    def accept(
        self,
        *,
        source: RunRecord[CfgT, ResultT] | None = None,
        parameter: ParameterWrites | None = None,
        module: Mapping[str, ModuleSpec] | None = None,
        waveform: Mapping[str, WaveformSpec] | None = None,
        records: Mapping[str, JsonObject] | None = None,
    ) -> str:
        """Accept results into this run's bound parameters, library and records.

        Global views write entry-level parameters.yaml and library.yaml;
        point views write only their own documents. Neither follows later focus.
        Pass the RunRecord used to calculate these values as source to verify it
        is the exact run saved by this handle. A mismatch raises ValueError before
        any ledger or document write. Omit source for caller-supplied values.
        An open edit of a destination document included in this writeback raises
        ValueError before the accepted event. Save or finish that edit first.

        parameter maps dotted parameter paths to working-unit JSON/complex values
        or (value, metadata) pairs. A plain value keeps the path's existing
        metadata. A pair replaces it with the caller's opaque string-keyed YAML
        mapping in the same parameter commit; {} clears it. The second item must be
        such a mapping; anything else, including a number or None, raises
        ValidationError before the ledger append. Keys such as stderr are not
        interpreted. module and waveform map library keys to named persistent Specs,
        not raw dictionaries. Pass concrete parameter paths and library keys.
        At least one mapping must be nonempty.
        records maps concrete component names (not role aliases) to JSON field
        dictionaries. Device fields and units are optional and preserved as
        provided; the caller owns their consistency. Only run_id, point, UTC at
        and source are set automatically, overriding these keys if supplied.
        No live aliases, device state or cfg are consulted for record values.

        Append one accepted event, then apply parameter, module, waveform and
        records in that order, preserving each mapping's iteration order.
        Point and library each commit one document batch; records append individually.
        A group failure raises WritebackApplyError with event_id/applied and the
        original cause; ledger append fails unchanged. The first failure stops
        later groups; prior groups and the event remain. No rollback or retry
        is provided. Library writes store only Specs, without leaf sources.
        Parameter metadata receives no event, run or time.
        Return the accepted event ID after all items succeed.
        """
        if source is not None and source is not self._source:
            raise ValueError(
                "Save the calibration's source run before accepting its results"
            )
        if not parameter and not module and not waveform and not records:
            raise ValueError("accept requires at least one nonempty mapping")
        if (parameter and self._point.parameters.has_open_edit) or (
            (module or waveform) and self._point.library.has_open_edit
        ):
            raise ValueError(
                "Finish the destination document edit before accepting results"
            )
        items: list[WritebackItem] = list(self._parameter_writebacks(parameter or {}))
        for path, spec in (module or {}).items():
            items.append(ModuleWriteback(path, spec))
        for path, spec in (waveform or {}).items():
            items.append(WaveformWriteback(path, spec))
        for component, fields in (records or {}).items():
            items.append(RecordWriteback(component, fields))
        return apply_writeback(
            tuple(items),
            target=BoundDocumentWritebackTarget(
                self._point.parameters, self._storage, library=self._point.library
            ),
            evidence=WritebackEvidence(
                run_id=self.run_id,
                origin="notebook",
            ),
        ).event_id

    def _parameter_writebacks(
        self, values: ParameterWrites
    ) -> Iterator[ParameterWriteback]:
        if not values:
            return
        document = snapshot(self._point.parameters)
        for path, item in values.items():
            if isinstance(item, tuple):
                value, raw_metadata = item
                metadata = TypeAdapter(YamlMap).validate_python(
                    raw_metadata, strict=True
                )
            else:
                value, metadata = item, None
            actual_path = resolve_path(document, path)
            yield ParameterWriteback(actual_path, value, metadata)

    def _artifacts(self) -> tuple[SaveArtifact, ...]:
        artifacts = [
            SaveArtifact(
                ArtifactRef("run", "measurement_data"),
                (self._data,),
            )
        ]
        analysis_members: list[FigureItem | AnalysisItem] = [
            FigureItem(ArtifactKey("analysis", "results", "figure", name), figure)
            for name, figure in self._figures.items()
        ]
        post_members: list[FigureItem | AnalysisItem] = []
        for document in self._analysis:
            member = AnalysisItem(
                ArtifactKey(document.pane, "results", "analysis", document.pane),
                document,
            )
            if document.pane == "analysis":
                analysis_members.append(member)
            else:
                post_members.append(member)
        if analysis_members:
            artifacts.append(
                SaveArtifact(
                    ArtifactRef("analysis", "results"), tuple(analysis_members)
                )
            )
        if post_members:
            artifacts.append(
                SaveArtifact(
                    ArtifactRef("post_analysis", "results"), tuple(post_members)
                )
            )
        return tuple(artifacts)
