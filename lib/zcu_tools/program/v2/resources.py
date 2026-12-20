"""Data memory, compiler sweep registers and readout-route ownership of v2 programs."""

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import TypedDict, override

import numpy as np
from numpy.typing import NDArray
from qick.asm_v2 import QickProgramV2, QickRawParam

from .macro.write_reg import WriteRegOp, fits_literal
from .table_param import CycleTable, TableRawParam


class _RegisterOptions(TypedDict, total=False):
    """Non-null QICK allocation inputs, omitted to request automatic allocation."""

    name: str
    addr: int
    init: QickRawParam


class ProgramResourcesMixin(QickProgramV2):
    """Add int32 dmem, shared compiler sweep registers and protected readout routes.

    Base of every v2 program. Other QICK declaration and compilation behavior
    is unchanged. Arguments pass to QickProgramV2.
    """

    def __init__(self, *args, **kwargs):
        # Set inside shared_sweep_registers: the sums its code needs formed first.
        self._time_sums: list[WriteRegOp] | None = None
        # Registers of the compiler's own sweeps in this compile, one per equal
        # sweep: tables by their cycles, linear sweeps by start word and
        # (loop, nonzero step) pairs.
        self._table_registers: dict[CycleTable, str] = {}
        self._line_registers: dict[tuple[int, frozenset[tuple[str, int]]], str] = {}
        super().__init__(*args, **kwargs)

    def _init_declarations(self) -> None:
        # QICK starts every build here, so a rebuild never keeps the last one's data.
        self._dmem_buffer: list[int] = []
        self._template_names: set[str] = set()
        self._protected_gen_routes: dict[int, str] = {}
        self._protected_ro_routes: dict[int, str] = {}
        super()._init_declarations()

    def _make_asm(self) -> None:
        # QICK forgets every register at the start of a build.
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
        if (
            self._time_sums is not None
            and init is not None
            and name is None
            and addr is None
            and not allow_reuse
        ):
            return self._shared_sweep_register(init, self._time_sums)
        return self._own_register(name, addr, init, allow_reuse=allow_reuse)

    def _own_register(
        self,
        name: str | None,
        addr: int | None,
        init: QickRawParam | None,
        *,
        allow_reuse: bool = False,
    ) -> str:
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
        """Give equal unnamed sweeps requested in this compiler scope one register.

        Use it only around the preprocess of one macro that reads these
        registers: the loop ends own every write. A table a constant away from a
        stored one gets a temporary register instead. Translate the yielded
        writes just before that macro to fill the temporaries.

        A Program hook the macro calls, such as an overridden set_timestamp, also
        runs in this scope. It must name any register it wants to write.
        """
        previous = self._time_sums
        self._time_sums = sums = []
        try:
            yield sums
        finally:
            self._time_sums = previous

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
        return self.add_reg(name=f"time_sum_{index}", allow_reuse=True)

    def _shared_sweep_register(self, init: QickRawParam, sums: list[WriteRegOp]) -> str:
        """Return the register of an equal compiler sweep, allocating the first.

        For a table a constant away from a stored one, append its sum to sums.
        """
        if not isinstance(init, TableRawParam):
            if init.steps is None:
                raise RuntimeError("a sweep register needs its steps resolved first")
            steps = {loop: s["step"] for loop, s in init.steps.items() if s["step"]}
            line = (init.start, frozenset(steps.items()))
            if line not in self._line_registers:
                self._line_registers[line] = self._own_register(None, None, init)
            return self._line_registers[line]
        table = CycleTable(init.loop, init.values)
        near = self.shared_table_register(table)
        if near is not None and near[1]:
            register, cycles = near
            for made in sums:
                if (made.lhs, made.rhs) == near:
                    return made.dst
            target = self._time_sum_register(len(sums))
            sums.append(WriteRegOp(dst=target, lhs=register, op="+", rhs=cycles))
            return target
        if table not in self._table_registers:
            step = init.even_step
            # A linear sweep steps once past its last point before it resets.
            if step is None or abs(init.values[-1] + step) >= 2**31:
                register = self._own_register(None, None, init)
            else:
                spans = {init.loop: step * (len(init.values) - 1)} if step else {}
                linear = QickRawParam(init.par, init.start, spans)
                linear.to_steps(self.loop_dict)
                register = self._shared_sweep_register(linear, sums)
            self._table_registers[table] = register
        return self._table_registers[table]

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
