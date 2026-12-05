"""Record structural positions while QICK lowers the native program once."""

from collections.abc import Callable

from qick.asm_v2 import (
    AveragerProgramV2,
    CloseLoop,
    CondJump,
    Jump,
    Macro,
    OpenLoop,
)
from qick.asm_v2 import (
    Label as QickLabel,
)

from ..ir import CompiledStream
from ..ir.compiled_stream import CONTROL_JUMP, CONTROL_LABEL
from ..ir.instructions import LabelInst, MetaInst
from ..ir.labels import Label
from ..ir.linker import IRLinker
from ..macro.structure import native_loop_sweeps


class _Observation(Macro):
    """Zero-word sidecar. Leave QICK's preprocess and translation order intact."""

    def __init__(self, note: Callable[[int], None]) -> None:
        super().__init__()
        self._note = note

    def translate(self, prog: AveragerProgramV2) -> None:
        self._note(prog.p_addr)


class NativeCompileObserver:
    """Collect body, loop and label positions without writing any instructions.

    One observer belongs to one native QICK compile. The caller inserts body
    boundaries, marks named control and loops, compiles normally, then may
    derive a detached stream.
    """

    def __init__(self) -> None:
        self._metadata: list[dict[str, object]] = []

    def boundary(self, name: str) -> Macro:
        """Return the marker to append immediately at body_start or body_end."""
        return self._marker("TIMING_BOUNDARY", name)

    def mark_body_control(self, prog: AveragerProgramV2, first: int) -> None:
        """Mark native label/jump macros from index first through the body end.

        Leave raw ASM and expanded loop backedges unmarked. The frontend checks
        the markers against the actual lowered instructions, not the macro types
        (ADR-0083).
        """
        body: list[Macro] = []
        for macro in prog.macro_list[first:]:
            if isinstance(macro, QickLabel):
                body.append(
                    self._marker(CONTROL_LABEL, macro.label, {"label": macro.label})
                )
            elif isinstance(macro, (Jump, CondJump)):
                conditional = isinstance(macro, CondJump)
                body.append(
                    self._marker(
                        CONTROL_JUMP,
                        macro.label,
                        {
                            "target": macro.label,
                            "conditional": conditional,
                            "test": macro.test if conditional else None,
                        },
                    )
                )
            body.append(macro)
        prog.macro_list[first:] = body

    def mark_loops(self, prog: AveragerProgramV2) -> None:
        """Insert sidecars around existing native QICK loop macros before lowering."""
        macros: list[Macro] = []
        loops: list[str] = []
        for macro in prog.macro_list:
            if isinstance(macro, OpenLoop):
                loops.append(macro.name)
                macros.extend(
                    (
                        self._open_loop(prog, macro),
                        macro,
                        self._marker("LOOP_BODY_START", macro.name),
                    )
                )
            elif isinstance(macro, CloseLoop) and loops:
                name = loops.pop()
                macros.extend(
                    (
                        self._marker("LOOP_BODY_END", name),
                        macro,
                        self._marker("LOOP_END", name),
                    )
                )
            else:
                macros.append(macro)
        prog.macro_list = macros

    def label(self, name: str, position: int) -> None:
        """Retain the position and insertion order of one compiled label."""
        self._append_marker(LabelInst(Label(name)), position)

    def stream(self, prog: AveragerProgramV2) -> CompiledStream:
        """Detach QICK's resolved instructions and labels with the observed markers."""
        return CompiledStream.from_instructions(
            IRLinker().unlink(prog.prog_list, prog.labels, self._metadata)
        )

    def _marker(
        self, kind: str, name: str, info: dict[str, object] | None = None
    ) -> Macro:
        return _Observation(
            lambda position: self._record(kind, name, position, info or {})
        )

    def _open_loop(self, prog: AveragerProgramV2, macro: OpenLoop) -> Macro:
        def note(position: int) -> None:
            # QICK has preprocessed all macros and resolved the native sweeps.
            self._record(
                "LOOP_START",
                macro.name,
                position,
                {
                    "n": macro.n,
                    "native": True,
                    "counter_reg": prog.reg_dict[macro.name].full_addr(),
                    "tables": {},
                    "sweeps": native_loop_sweeps(prog, macro.name),
                },
            )

        return _Observation(note)

    def _record(
        self, kind: str, name: str, position: int, info: dict[str, object]
    ) -> None:
        self._append_marker(MetaInst(type=kind, name=name, info=info), position)

    def _append_marker(self, marker: LabelInst | MetaInst, position: int) -> None:
        row = marker.to_dict()
        row["p_addr"] = position
        self._metadata.append(row)
