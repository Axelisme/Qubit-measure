"""Typed async recipe declarations and GUI convenience operations.

The GUI owns Form validation, source capture and operation admission. Work
helpers await the shared worker host; edits, saves and writeback are synchronous.
Only explicit questions expose authored evidence to the responder.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from inspect import Parameter, iscoroutinefunction, signature
from json import dumps
from math import isfinite
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    Protocol,
    Self,
    get_args,
    get_type_hints,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    WithJsonSchema,
    field_validator,
    model_validator,
)
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core import PydanticOmit, PydanticUndefined, core_schema

from zcu_tools.analysis.fitting.quality import FitQuality as FitQuality
from zcu_tools.analysis.fitting.quality import QualityIssue as QualityIssue
from zcu_tools.cfg_model.template_nodes import Expr as Expr
from zcu_tools.core.script_protocol import OperationStatus
from zcu_tools.format_version import YamlValue
from zcu_tools.mcp.measure.raw_save import SaveOutput
from zcu_tools.mcp.measure.recipe_details import RecipeFailure
from zcu_tools.mcp.measure.recipe_form import dotted_path, field_path
from zcu_tools.mcp.measure.recipe_writeback import (
    InvalidWritebackSelectionError as InvalidWritebackSelectionError,
)
from zcu_tools.mcp.measure.recipe_writeback import (
    WritebackAnswer as WritebackAnswer,
)
from zcu_tools.mcp.measure.recipe_writeback import (
    WritebackReceipt as WritebackReceipt,
)
from zcu_tools.mcp.measure.recipe_writeback import (
    WritebackSelection,
)
from zcu_tools.mcp.measure.recipe_writeback import (
    WritebackStageNotAnalyzedError as WritebackStageNotAnalyzedError,
)

if TYPE_CHECKING:
    from zcu_tools.mcp.measure.recipe_runtime import RecipeRuntime


class Keep:
    """Python-only omitted-input marker; use KEEP, never a JSON string or null.

    In a RecipeInputs subclass, annotate optional Form inputs as T | None | Keep
    and default them to KEEP. Omission retains the Form; explicit None clears it.
    """

    @classmethod
    def __get_pydantic_core_schema__(
        cls, _source: object, _handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        return core_schema.is_instance_schema(cls)

    @classmethod
    def __get_pydantic_json_schema__(
        cls, _schema: core_schema.CoreSchema, _handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        raise PydanticOmit

    def __deepcopy__(self, _memo: dict[int, object]) -> Keep:
        return self


# A separate omitted marker is necessary because None is a real Form edit.
KEEP = Keep()


type FormPath = tuple[str | int, ...]
"""Nonempty logical field tuple; integers are original full-list indexes."""
type FormValue = (
    str
    | int
    | float
    | complex
    | bool
    | None
    | Expr
    | dict[str, YamlValue]
    | BaseModel
    | list[FormValue]
    | tuple[FormValue, ...]
)
"""Native values, named Form models or unevaluated JSON Form input mappings.

Expr carries unevaluated text. Structured input accepts the existing authored
ModuleRef, ModuleInline, SweepInput branches and Log/List integer-point models
through their BaseModel base. These have no equivalent typed input carrier in
the current remote contract. The GUI owner validates their declared shape,
source and path compatibility; arbitrary BaseModel subclasses gain no new
semantics. JSON mappings retain expression tags, structured sweep values and
nested content for owner validation. They are not a shortcut for selecting
module sources. MCP does not hold a live Form object.
Lists and tuples retain their original order. Values use declared field units.
None passed to set clears nullable input; KEEP alone retains it.
"""


@dataclass(frozen=True)
class FormError:
    """One owner-reported logical validation error.

    path identifies the consuming field with original list indexes; () means
    the whole Form. message is the owner's diagnostic, not a synthesized error.
    """

    path: FormPath
    message: str


@dataclass(frozen=True)
class FormSource:
    """Nearest captured reference supplying a field observation.

    key is the actual captured library key, not an alias. namespace distinguishes
    module from waveform references. path is the field's path inside that Spec.
    Reading a source does not refresh it or grant permission to edit through it.
    """

    key: str
    namespace: Literal["module", "waveform"]
    path: FormPath


@dataclass(frozen=True)
class FormField:
    """Detached single-turn Form observation, even when the whole cfg is invalid.

    value is the owner's ordinary YamlValue, including structured mappings.
    This read-only output does not infer an authored model. Authors may decode
    a mapping with TypeAdapter.
    value_status is available, missing or unavailable; available None is a
    genuine null, not a missing-value marker. errors contains directed failures
    at this field, consuming ancestors or descendants. source is the nearest
    captured reference, or None. lock reports a fixed selection,
    fixed value or declaration readonly constraint; it does not follow source.
    fields lists logical direct-child field names. All values are detached.
    Reading does not install defaults, copy refs or validate the entire cfg.
    """

    value: YamlValue
    value_status: Literal["available", "missing", "unavailable"]
    errors: tuple[FormError, ...]
    source: FormSource | None
    lock: bool
    fields: tuple[str, ...]


_OVERRIDE_OPERATIONS = ("value", "select", "command")


class FieldEdit(BaseModel):
    """One override with a nonempty logical path array and exactly one operation.

    path contains literal field names and nonnegative integer indexes into the
    original list. value sets a native Form value, select chooses a label or
    library key, and command runs a declared field command. Explicit null is a
    value or selection, not omission. Apply with RecipeTab.apply_overrides.
    """

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "oneOf": [{"required": [op]} for op in _OVERRIDE_OPERATIONS]
        },
    )

    path: list[str | int] = Field(
        min_length=1,
        description="Logical Form path array of literal names and nonnegative indexes.",
    )
    value: Annotated[FormValue | Keep, WithJsonSchema({})] = Field(
        default_factory=lambda: KEEP,
        description='Native Form value in declared units; {"expr": ...} denotes an expression.',
    )
    select: str | None | Keep = Field(
        default_factory=lambda: KEEP,
        description="Exact option label or captured library key; null clears a nullable selector.",
    )
    command: str | Keep = Field(
        default_factory=lambda: KEEP,
        description="Name of a command declared for the field, such as to_inline.",
    )

    @model_validator(mode="after")
    def validate_operation(self) -> Self:
        """Reject absent or conflicting operations, counting explicit null."""
        operations = self.model_fields_set.intersection(_OVERRIDE_OPERATIONS)
        if len(operations) != 1 or isinstance(
            getattr(self, next(iter(operations))), Keep
        ):
            raise ValueError("Specify exactly one of value, select, command")
        return self

    @field_validator("path", mode="before")
    @classmethod
    def validate_path(cls, path: object) -> list[str | int]:
        """Reject non-array and invalid path segments before coercion."""
        if not isinstance(path, list):
            raise ValueError(
                "path must be an array of names and indexes, not a dotted string"
            )
        return list(field_path(path))


Overrides = Annotated[
    list[FieldEdit],
    Field(
        default_factory=list,
        description="Ordered Form edits after experiment values; omitted means no edits.",
    ),
]


SingleTarget = Annotated[
    str | None | Keep,
    Field(
        default_factory=lambda: KEEP,
        description="Concrete target for this Reset; omission/null keeps global aliases.",
    ),
]

ReuseTabId = Annotated[
    str | None | Keep,
    Field(
        default_factory=lambda: KEEP,
        description="Idle matching tab to Reset; omission/null opens a new tab.",
    ),
]


class RecipeInputs(BaseModel):
    """Fieldless validation base for authored recipe inputs.

    Unknown fields and non-finite numbers fail admission before a tab opens.
    Declare omittable Form fields as T | None | Keep = KEEP. Omission retains
    Form values; null clears or disables nullable Form fields.
    """

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "description": "Optional Form inputs: omission keeps the Form value; null clears or disables it."
        },
    )

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: object) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        for info in cls.model_fields.values():
            if Keep not in get_args(info.annotation):
                continue
            if isinstance(info.default, Keep):
                info.default = PydanticUndefined
                info.default_factory = lambda: KEEP
        cls.model_rebuild(force=True)


class RecipeReport(BaseModel):
    """Common report facts, without fit acceptance or writeback policy.

    Add experiment results in a subclass. Authors fill these facts explicitly;
    constructing a report does not analyze, save or apply writeback.
    """

    writeback_applied: bool = Field(
        default=False,
        description="True only when selected writeback items were successfully applied.",
    )
    analysis_failure: str | None = Field(
        default=None,
        description="Owner analysis failure reason; null when no failure is reported.",
    )
    fit_quality: FitQuality | None = Field(
        default=None,
        description="Owner fit diagnostics unchanged; null when no quality result is supplied.",
    )
    diagnostics: tuple[QualityIssue, ...] = Field(
        default=(),
        description="Owner diagnostic paths and reasons in original order, without acceptance thresholds.",
    )


def report_number(value: float | None) -> float | None:
    """Retain a finite scalar unchanged; return None for None, NaN or infinity.

    No rounding, unit conversion, fit selection or writeback decision occurs.
    """
    return value if value is not None and isfinite(value) else None


@dataclass(frozen=True)
class RunResult:
    """Terminal acquisition result, without an automatic save or analysis.

    status is completed or failed. run_id is the owner's acquisition identity,
    or None when none exists; it does not prove persistence. stop_requested
    is True when the GUI frontend sent Stop or an accepted selector cancel
    during this Run. It does not classify the returned data's completeness.
    """

    status: Literal["completed", "failed"]
    run_id: str | None
    stop_requested: bool = False


@dataclass(frozen=True)
class AnalysisResult[T]:
    """Analysis success or descendant cancellation.

    result is TypeAdapter(T).validate_python(summary) on success, or None after
    descendant cancellation. status is completed on success or failed after
    descendant cancellation; reason is None on success or the cancellation
    message. Analyze errors and incompatible fields raise without repair.
    Root cancellation raises ScriptCancelled after owner drain.
    """

    result: T | None
    status: Literal["completed", "failed"] = "completed"
    reason: str | None = None


@dataclass(frozen=True)
class SaveResult:
    """One combined synchronous raw/artifact Save attempt for a captured Run.

    status is failed when any output failed, otherwise completed. run_id is the
    acquisition identity, even when every output failed. outputs lists every file the GUI owner reported for this
    Save, in report order, each with its own path, status and error.
    A transport failure propagates without claiming an unreceived report. Reserved
    outputs are not saved files. Repeated saves never accumulate success claims.
    """

    status: Literal["completed", "failed"]
    run_id: str
    outputs: tuple[SaveOutput, ...]


@dataclass(frozen=True)
class RecipeRun:
    """One acquisition and its Save attempts in execution order.

    tab is its GUI locator; adapter is the registered name. run_id is the
    acquisition identity, or None before a known owner identity. status records
    completed/failed operation delivery. stop_requested is True when the GUI
    frontend sent Stop or an accepted selector cancel during this Run; it does
    not classify the returned data's completeness.
    saves retains the per-file results of each received GUI Save, including
    failed files. save_errors retains exceptions from Save on scope exit in
    occurrence order. No identity or completed status implies persistence.
    """

    tab: str
    adapter: str
    run_id: str | None
    status: Literal["completed", "failed"] = "completed"
    stop_requested: bool = False
    saves: tuple[SaveResult, ...] = ()
    save_errors: tuple[RecipeFailure, ...] = ()


@dataclass(frozen=True)
class RecipeOutcome[R: BaseModel]:
    """Engine-owned execution envelope; authors return only their report model.

    status is completed, cancelled or failed, determined by coroutine completion
    and host outcome, not by the report. report is the author's returned R, or
    None after script cancellation or failure. runs is the ordered
    acquisition history. Analysis content is not implicitly exposed here.
    """

    status: OperationStatus
    report: R | None
    runs: tuple[RecipeRun, ...]


class RecipeSession:
    """One execution's GUI binding; authors receive this from the host."""

    def __init__(self, runtime: RecipeRuntime) -> None:
        """Bind a runtime owning the connection, async host and acquisition history."""
        self._runtime = runtime

    def open_tab(
        self,
        adapter: str,
        *,
        target: Mapping[str, str | None | Keep] | None = None,
        reuse: str | None | Keep = None,
    ) -> RecipeTab:
        """Open adapter or validate reuse, then Reset its fixed Form capture.

        target maps alias names to concrete targets, for example {"qubit": "Q1"}.
        Omitted/KEEP/null entries retain global aliases for this Reset.
        reuse is an idle matching tab ID; KEEP/null opens a new tab.
        No automatic tab search or close occurs. Busy, mismatch, source and
        holder failures propagate without retry or fallback.
        """
        return self._runtime.open_tab(
            adapter,
            aliases={
                key: value
                for key, value in (target or {}).items()
                if value is not None and not isinstance(value, Keep)
            },
            reuse=None if isinstance(reuse, Keep) else reuse,
        )

    def device_unit(self, name: str) -> str:
        """Read a named device's cached flux value unit without hardware access.

        Return the owner's unit, such as A, V, native or none (missing valid
        cached Info). Unknown devices and owner/transport errors propagate.
        This never polls hardware or refreshes the device cache.
        """
        return self._runtime.device_unit(name)


class RecipeTab:
    """One GUI tab's Form edits and operations, with no calibration policy.

    Writes use nonempty dotted logical paths; decimal segments are original
    full-list indexes. read uses the same dotted paths. Owner admission and
    transport failures never trigger reconnect or retry. apply_overrides adds
    the failing entry's index and path to the exception.
    """

    def __init__(self, runtime: RecipeRuntime, tab: str, adapter: str) -> None:
        """Bind a Reset tab locator and its registered adapter; use session.open_tab."""
        self._runtime = runtime
        self.tab = tab
        self.adapter = adapter

    def read(self, path: str) -> FormField:
        """Observe one dotted logical field without editing sources.

        Decimal segments are original full-list indexes, as in tones.2.gain.
        Invalid local values remain visible as value_status/errors. Unknown or
        unreachable paths raise. Field validity does not prove whole-cfg validity.
        """
        return self._runtime.read_field(self.tab, path)

    def read_parameter(self, path: str, *, missing_ok: bool = False) -> YamlValue:
        """Read one fixed Open/Reset parameter path, for example $qubit.freq.

        Explicit null returns None. Missing leaves raise GuiRpcError with reason
        parameter_missing, unless missing_ok=True. Malformed paths, unknown
        roles, unavailable sources and transport errors always propagate.
        This does not read the session's live context or refresh any capture.
        """
        return self._runtime.read_parameter(self.tab, path, missing_ok=missing_ok)

    def set[V: FormValue](self, path: str, value: FormValue | list[V] | Keep) -> None:
        """Replace one dotted-path field with native input or Expr.

        Decimal segments are original list indexes, for example tones.2.gain.
        KEEP skips mutation. None clears nullable input. Invalid drafts remain editable;
        structural, source and readonly errors propagate. No source selection,
        conversion, defaults or unit inference occurs.
        """
        if not isinstance(value, Keep):
            self._runtime.set_field(self.tab, dotted_path(path), value)

    def select(self, path: str, option: str | None | Keep) -> None:
        """Select an owner Form option at a dotted logical path.

        option is an exact Form label or captured module key. Inline options
        use the owner converter and its same-name/type inheritance policy.
        Use command(path, "to_inline") for an explicit fixed-source copy.
        None disables only nullable selectors. KEEP skips mutation. Unknown or
        ambiguous options, nonnullable null, ref ancestry and readonly
        restrictions raise without changing input. Legal invalid drafts remain.
        """
        if not isinstance(option, Keep):
            self._runtime.select(self.tab, dotted_path(path), option)

    def command(self, path: str, name: str) -> None:
        """Run a command declared by the owner at a dotted logical path.

        For example, to_inline copies a reference from the fixed capture and
        preserves child keys. The owner rejects unavailable commands.
        """
        self._runtime.command(self.tab, dotted_path(path), name)

    def apply_overrides(self, overrides: Sequence[FieldEdit]) -> None:
        """Apply one owner operation per entry in order, without rollback.

        On failure, raise RuntimeError with the zero-based override index and
        its JSON path array. Earlier operations remain installed; later ones
        are not attempted.
        """
        for index, edit in enumerate(overrides):
            path = tuple(edit.path)
            try:
                if not isinstance(edit.value, Keep):
                    self._runtime.set_field(self.tab, path, edit.value)
                elif not isinstance(edit.select, Keep):
                    self._runtime.select(self.tab, path, edit.select)
                elif not isinstance(edit.command, Keep):
                    self._runtime.command(self.tab, path, edit.command)
            except Exception as exc:
                raise RuntimeError(
                    f"overrides[{index}] ({dumps(edit.path, ensure_ascii=False)}): {exc}"
                ) from exc

    def check_ready(self) -> None:
        """Validate the whole current Form and lowered cfg without mutation.

        Raise RecipeNeedsParameters containing every owner path and reason.
        This does not Run, refresh fixed captures or change the draft. Structural,
        source, transport and author failures propagate without retry.
        """
        self._runtime.check_ready(self.tab)

    async def run(self) -> RunResult:
        """Acquire the current cfg and retain its identity, without saving.

        Descendant cancellation returns completed with stop_requested=True.
        Root cancellation raises ScriptCancelled without starting a new Run;
        an in-flight Run drains and retains completion facts first. Synchronous
        finally Save remains available. Genuine operation/admission failures propagate.
        """
        return await self._runtime.run(self.tab, self.adapter)

    async def analyze[T](
        self,
        stage: Literal["primary", "post"],
        *,
        result: type[T],
        interactive: bool = False,
        updates: Mapping[str, YamlValue | Keep] | None = None,
    ) -> AnalysisResult[T]:
        """Analyze this Run and decode the owner summary as the author's T view.

        No automatic Save or preview occurs. Any analyze failure raises to the
        author with the operation's original error message, regardless of type.
        Descendant cancellation returns status="failed", result=None and reason.
        Root cancellation raises ScriptCancelled after owner drain. Invalid stages,
        stale sources, incompatible summary fields and transport errors propagate.
        updates maps the adapter's analysis parameter names to ordinary values
        in their declared units; no conversion or Form expression evaluation
        occurs. None or an empty mapping keeps the owner's current parameters.
        KEEP entries are omitted before sending updates to the owner; all KEEP
        is equivalent to no updates. Explicit null values reach the owner
        unchanged. Unknown names and incompatible values fail owner validation
        before analysis starts.
        Updates and analysis share one tracked operation, including Post.
        interactive=True enables native PendingAnalysis/tab_interact/done
        handoff before this await resumes. answer only handles explicit questions.
        """
        filtered_updates = (
            None
            if updates is None
            else {
                key: value
                for key, value in updates.items()
                if not isinstance(value, Keep)
            }
        )
        return await self._runtime.analyze(
            self.tab, stage, result, interactive=interactive, updates=filtered_updates
        )

    def preview(self, pane: Literal["run", "analysis", "post"] = "run") -> None:
        """Attach the pane's current PNG as MCP image content, without saving it.

        Missing/superseded content and transport errors propagate. No image is
        implicitly included in the authored report or read by status().
        """
        self._runtime.preview(self.tab, pane)

    def save(self) -> SaveResult:
        """Synchronously save raw data and completed artifacts not saved yet.

        With everything already saved, write nothing and return no outputs.
        One RPC finishes on the GUI owner; there is no Save operation to await.
        Retain its per-file results for this attempt in runs, and propagate
        transport/admission errors. Per-output failures remain in the results.
        Repeated saves are independent receipts, not accumulated success claims.
        """
        return self._runtime.save(self.tab)

    def save_on_exit(self) -> AbstractContextManager[None]:
        """After a Run returns, wrap its analysis and writeback in a Save scope.

        Enter on the recipe worker to fix that Run. Leaving the block, including
        on return or cancellation, attempts one synchronous Save of that source
        and retains its receipt. Entering before a Run has been acknowledged
        raises RuntimeError. Save errors propagate on normal exit or script
        cancellation. When an ordinary exception leaves the block and Save
        also fails, the block exception propagates with both execution diagnostics.
        The Run retains any cleanup exception in save_errors.
        """
        return self._runtime.save_on_exit(self.tab)

    async def ask_writeback(
        self, *, stage: Literal["primary", "post"] | None = None
    ) -> WritebackAnswer:
        """Ask about candidates from stage, or all analyzed stages if None.

        A specified stage without a completed analysis for the current run
        raises WritebackStageNotAnalyzedError. An empty proposal returns a
        declined answer immediately. For a nonempty proposal, render the
        named analysis PNGs and write session preview files before asking.
        The files last until MCP shutdown. Preview and figure errors propagate.
        Script cancellation raises ScriptCancelled.
        Each call replaces the tab's proposal. Pass the latest answer's
        selections to accept_writeback to apply them.
        """
        question = self._runtime.writeback_question(self.tab, stage=stage)
        if question is None:
            return WritebackAnswer(accepted=False, selections=())
        return await self._runtime.host.ask(question)

    def accept_writeback(
        self, selections: Sequence[WritebackSelection]
    ) -> WritebackReceipt:
        """Apply selected IDs and optional edits, Primary then Post.

        Use selections from the latest proposal for this tab. Repeated or unknown
        IDs raise before Apply. The GUI owner validates edits and writes the
        resulting plans at the current destinations. Existing draft edits and
        retargets remain in effect. Confirmed prefixes survive write failures.
        """
        return self._runtime.accept_writeback(self.tab, selections)


class _RecipeInputSchema(GenerateJsonSchema):
    """Present recipe properties without generated titles; keep authored titles."""

    def field_title_should_be_set(self, schema: object) -> bool:
        """Ignore schema; leave property titles to explicit author declarations."""
        del schema
        return False


@dataclass(frozen=True)
class RecipeDeclaration:
    """What one recipe file defines, without import-time registration or I/O.

    name labels executions and cancel paths; it need not match the file name.
    description explains its operations/handoffs. inputs
    is the authored BaseModel inferred from the function's second parameter.
    _body preserves its input/report pairing at the reflection boundary.
    """

    name: str
    description: str
    inputs: type[BaseModel]
    _body: Callable[
        [RecipeSession, BaseModel], Coroutine[object, object, BaseModel]
    ] = field(repr=False)

    def coroutine(
        self,
        session: RecipeSession,
        inputs: BaseModel,
    ) -> Coroutine[object, object, BaseModel]:
        """Bind validated inputs without running authored code; host owns execution."""
        return self._body(session, inputs)

    def input_schema(self) -> dict[str, Any]:
        """Return the JSON schema that execution inputs must match.

        Generated property titles are left out; authored titles remain. An input
        model that pydantic cannot describe raises its PydanticUserError.
        """
        return self.inputs.model_json_schema(schema_generator=_RecipeInputSchema)


class RecipeDecorator(Protocol):
    """Infer separate Inputs and Report models from an async authored function."""

    def __call__[I: BaseModel, R: BaseModel](
        self,
        function: Callable[[RecipeSession, I], Coroutine[object, object, R]],
    ) -> RecipeDeclaration:
        """Capture async (session, inputs:I)->R, rejecting invalid signatures."""
        raise NotImplementedError


def recipe(name: str, description: str) -> RecipeDecorator:
    """Declare async (session, inputs:BaseModel)->Report without running it.

    name/description must be nonblank. Assign the returned declaration to the
    file's DEFINITION, which recipe_run executes. Inputs and Report must be named
    BaseModel subclasses. No registry, mandatory overrides or GUI connection is
    created.
    """
    if not name.strip() or not description.strip():
        raise ValueError("Recipe name and description must be nonblank")
    return _RecipeDecorator(name, description)


@dataclass(frozen=True)
class _RecipeDecorator:
    name: str
    description: str

    def __call__[I: BaseModel, R: BaseModel](
        self,
        function: Callable[[RecipeSession, I], Coroutine[object, object, R]],
    ) -> RecipeDeclaration:
        if not iscoroutinefunction(function):
            raise TypeError("Recipe must be a coroutine function")
        parameters = tuple(signature(function).parameters.values())
        if len(parameters) != 2 or any(
            item.kind
            not in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
            for item in parameters
        ):
            raise TypeError("Recipe must accept exactly two positional parameters")
        hints = get_type_hints(function)
        inputs = hints.get(parameters[1].name)
        if not isinstance(inputs, type) or not issubclass(inputs, BaseModel):
            raise TypeError("Recipe inputs annotation must be a FormModel class")
        returned = hints.get("return")
        if not isinstance(returned, type) or not issubclass(returned, BaseModel):
            raise TypeError("Recipe return annotation must be a Report model")

        input_model: type[I] = hints[parameters[1].name]

        def body(
            session: RecipeSession,
            values: BaseModel,
        ) -> Coroutine[object, object, BaseModel]:
            return function(session, input_model.model_validate(values))

        return RecipeDeclaration(self.name, self.description, inputs, body)
