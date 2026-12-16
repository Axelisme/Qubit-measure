"""Component selection shared by analysis callers without GUI state (ADR-0072)."""

from dataclasses import dataclass, field
from pathlib import Path

from zcu_tools.resources.document_names import PARAMETERS_FILENAME
from zcu_tools.resources.entry import ResultEntry, snapshot
from zcu_tools.resources.entry.schema import ComponentSchema, ParameterDocument


def open_analysis_entry(path: Path) -> ResultEntry:
    """Read the exact entry without changing its Result or Database tree.

    The path must identify an existing directory with parameters.yaml. A wrong
    directory or invalid header raises ValueError; other I/O errors propagate.
    No files or directories are created under the entry, its Result root, or
    its bound Database root.
    """
    root = path.resolve()
    if not root.name:
        raise ValueError(
            f"{root}: not an entry directory; expected {PARAMETERS_FILENAME}."
        )
    try:
        return ResultEntry.open(
            root.name,
            result_root=root.parent,
            database_root=root.parent.parent / "Database",
        )
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ValueError(
            f"{root}: not an entry directory; expected {PARAMETERS_FILENAME}."
        ) from exc


@dataclass(frozen=True)
class ExportTarget:
    """A named fluxonium component selected in an opened Result entry.

    entry is the existing ResultEntry; component is an explicit global name,
    not an alias. Construction reads the entry's held global snapshot without
    writing and raises ValueError if the component is absent or not a fluxonium.
    """

    entry: ResultEntry
    component: str
    _kind: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        document = snapshot(self.entry.parameters())
        model = self._require_present(document)
        if self.component not in fluxonium_components(document):
            raise ValueError(
                f"Component {self.component!r} must be a fluxonium qubit, got {model.kind!r}."
            )
        object.__setattr__(self, "_kind", model.kind)

    def require_current(self, document: ParameterDocument) -> ComponentSchema:
        """Return the selected model from a freshly loaded global document.

        Pass the detached document read for export. A removed or retyped
        component raises ValueError; reselect it before exporting again.
        """
        model = self._require_present(document)
        if model.kind != self._kind:
            raise ValueError(
                f"Component {self.component!r} changed kind from {self._kind!r} "
                f"to {model.kind!r}. Reselect the qubit before exporting."
            )
        return model

    def _require_present(self, document: ParameterDocument) -> ComponentSchema:
        model = document.components.get(self.component)
        if model is None:
            raise ValueError(
                f"Component {self.component!r} does not exist in entry {self.entry.result_path.name!r}."
            )
        return model


# ADR-0072: analysis apps and scripts share one fluxonium kind rule.
def fluxonium_components(document: ParameterDocument) -> tuple[str, ...]:
    """Return component names in document order for the fluxonium kind family.

    Include the exact kind and its slash-delimited subkinds. Do not modify
    the supplied parameter document.
    """
    kind = "qubit/fluxonium"
    return tuple(
        name
        for name, model in document.components.items()
        if model.kind == kind or model.kind.startswith(f"{kind}/")
    )
