"""Notebook authoring handles for one global or point scope."""

from dataclasses import dataclass

from zcu_tools.resources.context.library import ModuleLibrary

from .aliases import AliasFile
from .parameter_view import ParameterFile
from .views import source_path


@dataclass(frozen=True)
class DocumentSet:
    """Three independently editable documents bound to one entry scope.

    Obtain the set through ResultEntry.documents(). parameters holds component
    and general values, library holds typed module and waveform Specs, and
    aliases holds authored strings or lists in their original order. All three
    use explicit save() for direct edits and commit edit() on normal exit.
    Each commit concerns its own file. Snapshots for acquired runs use committed
    content. Constructing a set with different scope directories raises ValueError.
    """

    parameters: ParameterFile
    library: ModuleLibrary
    aliases: AliasFile

    def __post_init__(self) -> None:
        directory = source_path(self.parameters).resolve().parent
        if (
            self.library.source_path.parent != directory
            or self.aliases.read().revision.path.parent != directory
        ):
            raise ValueError(
                "DocumentSet files must all belong to the same entry scope"
            )
