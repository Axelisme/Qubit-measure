"""Data memory, compiler sweep registers and readout-route ownership of v2 programs."""

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import NamedTuple, TypedDict, override

import numpy as np
from numpy.typing import NDArray
from qick.asm_v2 import Macro, QickParam, QickProgramV2, QickRawParam, TimedMacro

from .macro.write_reg import WriteRegOp, fits_literal
from .table_param import CycleTable, TableRawParam


class _RegisterOptions(TypedDict, total=False):
    """Non-null QICK allocation inputs, omitted to request automatic allocation."""

    name: str
    addr: int
    init: QickRawParam


@dataclass(frozen=True)
class TimeOperand:
    """Read register (a QICK name or alias) plus offset in signed tProc cycles."""

    register: str
    offset: int = 0


class ConvertedTime(NamedTuple):
    """QICK's rounded microseconds and the literal cycles or register to read."""

    rounded: QickParam
    operand: int | str


class _TimeReader:
    """QICK preprocess view for exact macro types that only read converted times.

    TimedMacro.convert_time requests a sweep through add_reg. Program hooks
    stay bound to the real program, so their own allocations are writable.
    """

    def __init__(self, program: "ProgramResourcesMixin") -> None:
        self.program = program

    def __getattr__(self, name: str):
        return getattr(self.program, name)

    def add_reg(self, *, init: QickRawParam) -> str:
        return self.program.read_time_register(init)


class ProgramResourcesMixin(QickProgramV2):
    """Add int32 dmem, shared compiler sweep registers and protected readout routes.

    loop_table_offsets maps rotated signed int32 words to their shared DMEM
    offset for compiler-owned loop loads, independent of the updating loop.
    Base of every v2 program. Other QICK declaration and compilation behavior
    is unchanged. Arguments pass to QickProgramV2.
    """

    def __init__(self, *args, **kwargs):
        self._time_sums: dict[TimeOperand, str] | None = None
        self._sum_registers: list[str] = []
        # Registers of the compiler's own sweeps in this compile, one per equal
        # sweep: tables by their cycles, linear sweeps by start word and
        # (loop, nonzero step) pairs.
        self._table_registers: dict[CycleTable, str] = {}
        self._line_registers: dict[tuple[int, frozenset[tuple[str, int]]], str] = {}
        super().__init__(*args, **kwargs)

    def _init_declarations(self) -> None:
        # QICK starts every build here, so a rebuild never keeps the last one's data.
        self._dmem_buffer: list[int] = []
        self.loop_table_offsets: dict[tuple[int, ...], int] = {}
        self._template_names: set[str] = set()
        self._protected_gen_routes: dict[int, str] = {}
        self._protected_ro_routes: dict[int, str] = {}
        super()._init_declarations()

    def _make_asm(self) -> None:
        # QICK forgets every register at the start of a build.
        self._sum_registers.clear()
        self._table_registers.clear()
        self._line_registers.clear()
        super()._make_asm()

    @override
    def add_reg(
        self,
        name: str | None = None,
        addr: int | None = None,
        init: QickRawParam | None = None,
        allow_reuse: bool = False,
    ) -> str:
        """Allocate a native register under QICK's rules and return its name.

        name/addr request an unused logical name/physical address; None lets QICK
        choose. init is an optional swept initial value. Each author call returns
        its own register, even for an equal init; only allow_reuse borrows one.
        """
        # QICK's annotations omit None although omission requests automatic allocation.
        options: _RegisterOptions = {}
        if name is not None:
            options["name"] = name
        if addr is not None:
            options["addr"] = addr
        if init is not None:
            options["init"] = init
        return super().add_reg(**options, allow_reuse=allow_reuse)

    @contextmanager
    def shared_sweep_registers(self) -> Generator[list[WriteRegOp]]:
        """Collect the temporary loads needed by one native time reader.

        Use the yielded instructions immediately before translating that reader.
        A nested reader must not borrow partially prepared sums from its caller.
        """
        previous = self._time_sums
        self._time_sums = {}
        sums: list[WriteRegOp] = []
        try:
            yield sums
            for operand, target in self._time_sums.items():
                sums.append(
                    WriteRegOp(
                        dst=target, lhs=operand.register, op="+", rhs=operand.offset
                    )
                )
        finally:
            self._time_sums = previous

    def preprocess_time_reader(self, macro: Macro) -> list[WriteRegOp]:
        """Preprocess a known read-only macro and return its register setup.

        Never pass an author subclass. Propagate QICK conversion and capacity errors.
        """
        with self.shared_sweep_registers() as sums:
            macro.preprocess(_TimeReader(self))
        return sums

    def convert_scalar_or_linear_time(self, value: float | QickParam) -> ConvertedTime:
        """Convert microseconds to a native operand, sharing equal linear sweeps.

        Use table_operand for tables. Raise ValueError for missing time and
        propagate QICK loop, conversion and register exhaustion errors.
        """
        reader = TimedMacro()
        rounded = reader.convert_time(_TimeReader(self), value, "t")
        if rounded is None:
            raise ValueError("timeline time cannot be None")
        return ConvertedTime(rounded, reader.t_regs["t"])

    def writable_time_target(self, target: str | None) -> str | None:
        """Use the requested destination unless loop updates own it.

        None tells the instruction planner to allocate a fresh temporary.
        """
        register = None if target is None else self.reg_dict.get(target)
        return None if register is not None and register.init is not None else target

    def shared_table_register(self, table: CycleTable) -> tuple[str, int] | None:
        """Return a shared register and the literal cycles that turn it into table.

        Return None when no register of this loop lies one such constant away.
        """
        for other, register in self._table_registers.items():
            distance = table.distance(other)
            if distance is not None and fits_literal(distance):
                return register, distance
        return None

    def _time_sum_register(self, index: int) -> str:
        """Return the temporary register for sum number index of one macro."""
        # Reuse only compiler-owned slots. An author may own any logical name.
        if index == len(self._sum_registers):
            self._sum_registers.append(self.add_reg())
        return self._sum_registers[index]

    def read_time_register(self, init: QickRawParam) -> str:
        """Resolve QICK's stepped time for a register-only instruction.

        A displaced table requires a temporary in the current reader scope.
        Raise RuntimeError for unresolved steps, missing scope or exhausted registers.
        """
        if not isinstance(init, TableRawParam):
            return self._linear_register(init)
        operand = self.table_operand(
            CycleTable(init.loop, init.values), allow_literal=False
        )
        if not operand.offset:
            return operand.register
        if self._time_sums is None:
            raise RuntimeError("a time sum requires a native reader")
        if operand not in self._time_sums:
            self._time_sums[operand] = self._time_sum_register(len(self._time_sums))
        return self._time_sums[operand]

    def _linear_register(self, init: QickRawParam) -> str:
        if init.steps is None:
            raise RuntimeError("a sweep register needs its steps resolved first")
        steps = {loop: s["step"] for loop, s in init.steps.items() if s["step"]}
        line = (init.start, frozenset(steps.items()))
        if line not in self._line_registers:
            self._line_registers[line] = self.add_reg(init=init)
        return self._line_registers[line]

    def table_step(
        self,
        raw: TableRawParam,
        *,
        can_increment: bool = True,
        must_reload: bool = False,
    ) -> int | None:
        """Validate the loop and return a fixed word increment, or None for DMEM.

        Set can_increment=False for fields without an adder. An untouched
        constant needs no increment even on those fields.
        Set must_reload when a body write could invalidate the previous word.
        Raise ValueError for an unknown loop or mismatched point count.
        """
        raw.to_steps(self.loop_dict)
        if must_reload:
            return None
        step = raw.even_step
        if step == 0 or can_increment:
            return step
        return None

    def loop_table_offset(self, raw: TableRawParam) -> int:
        """Store a validated table for loop-end loads and return its DMEM word offset.

        The initial word is already in the register or WMEM. Rotate it to the
        final row for reset. Only compiler-owned loads share the same bit patterns.
        The native loop reserves its own load scratch register.
        """
        words = raw.values
        rotated = tuple((v + 2**31) % 2**32 - 2**31 for v in (*words[1:], words[0]))
        if rotated not in self.loop_table_offsets:
            self.loop_table_offsets[rotated] = self.add_dmem(rotated)
        return self.loop_table_offsets[rotated]

    def table_operand(
        self, table: CycleTable, *, allow_literal: bool = True
    ) -> TimeOperand:
        """Place a cycle table at first read, allowing a signed ALU displacement.

        With allow_literal=False, keep constants in registers too. The reader must
        materialize any displacement before the instruction. Raise ValueError for
        an invalid loop or RuntimeError on register exhaustion.
        """
        if (
            allow_literal
            and len(set(table.words)) == 1
            and fits_literal(table.words[0])
        ):
            return TimeOperand("s0", table.words[0])
        shared = self.shared_table_register(table)
        if shared is not None:
            return TimeOperand(*shared)
        raw = TableRawParam(table.loop, table.words)
        step = self.table_step(raw)
        # A linear sweep steps once past its last point before it resets.
        if step is None or abs(table.words[-1] + step) >= 2**31:
            register = self.add_reg(init=raw)
        else:
            spans = {table.loop: step * (len(table.words) - 1)} if step else {}
            linear = QickRawParam(raw.par, raw.start, spans)
            linear.to_steps(self.loop_dict)
            register = self._linear_register(linear)
        self._table_registers[table] = register
        return TimeOperand(register)

    def allocate_template_name(self, base: str) -> str:
        """Reserve a program-local QICK pulse/config template name.

        base is the preferred nonempty name. Return base if unused, otherwise
        append _2, _3, etc., avoiding both reservations and registered pulses.
        The reservation lasts until this program is recompiled. Call during
        declaration, then register the template under the returned name.
        Empty base raises ValueError. No hardware or other program is changed.
        """
        if not base:
            raise ValueError("template base name must not be empty")
        name = base
        number = 2
        while name in self._template_names or name in self.pulses:
            name = f"{base}_{number}"
            number += 1
        self._template_names.add(name)
        return name

    def protect_readout_routes(
        self, owner: str, gen_ch: int, ro_chs: Sequence[int]
    ) -> None:
        """Protect successfully declared generator/ADC channels from redeclaration.

        Call after a module's declarations succeed, including in nested module
        init. owner is its diagnostic name; gen_ch and ro_chs are explicit
        logical channel indices already declared on this program. Future
        declare_gen/readout calls for these routes raise ValueError naming the
        owner and channel. Unprotected routes retain QICK's overwrite semantics.
        Missing declarations or already protected routes raise ValueError before
        changing any protection. No hardware lookup or route inference occurs.
        """
        if gen_ch not in self.gen_chs:
            raise ValueError(f"{owner}: generator route {gen_ch} is not declared")
        if gen_ch in self._protected_gen_routes:
            raise ValueError(
                f"{owner}: generator route {gen_ch} already protected by "
                f"{self._protected_gen_routes[gen_ch]}"
            )
        for ch in ro_chs:
            if ch not in self.ro_chs:
                raise ValueError(f"{owner}: readout route {ch} is not declared")
            if ch in self._protected_ro_routes:
                raise ValueError(
                    f"{owner}: readout route {ch} already protected by "
                    f"{self._protected_ro_routes[ch]}"
                )
        self._protected_gen_routes[gen_ch] = owner
        self._protected_ro_routes.update((ch, owner) for ch in ro_chs)

    def declare_gen(self, ch: int, *args, **kwargs) -> None:
        """Delegate QICK declaration arguments unchanged unless ch is protected.

        A protected generator raises ValueError with its owner and channel;
        unprotected generators retain the inherited QICK declaration contract.
        """
        if ch in self._protected_gen_routes:
            raise ValueError(
                f"{self._protected_gen_routes[ch]}: generator route {ch} is protected"
            )
        super().declare_gen(ch, *args, **kwargs)

    def declare_readout(self, ch: int, *args, **kwargs) -> None:
        """Delegate QICK declaration arguments unchanged unless ch is protected.

        A protected ADC raises ValueError with its owner and channel;
        unprotected ADCs retain the inherited QICK declaration contract.
        """
        if ch in self._protected_ro_routes:
            raise ValueError(
                f"{self._protected_ro_routes[ch]}: readout route {ch} is protected"
            )
        super().declare_readout(ch, *args, **kwargs)

    def add_dmem(self, values: Sequence[int]) -> int:
        """Append int32 words and return their zero-based start in shared dmem.

        Allocation follows call order; compilation converts all words to int32.
        Invalid or out-of-range values fail at NumPy compilation, as in QICK.
        """
        offset = len(self._dmem_buffer)
        self._dmem_buffer.extend(values)
        return offset

    # tolerated: QICK infers None from its empty base implementation; compile_datamem documents ndarray or None.
    def compile_datamem(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
    ) -> NDArray[np.int32] | None:
        """Return all allocated words as int32, or None for an empty buffer."""
        if len(self._dmem_buffer) == 0:
            return None

        return np.array(self._dmem_buffer, dtype=np.int32)
