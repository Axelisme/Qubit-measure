"""Native QICK operations annotated without replacing their control shell."""

from collections.abc import Sequence
from copy import copy

from qick.asm_v2 import (
    AsmInst,
    CloseLoop,
    ConfigReadout,
    Delay,
    Macro,
    OpenLoop,
    Pulse,
    QickParam,
    QickProgramV2,
    QickRawParam,
    ReadDmem,
    ReadWmem,
    TimedMacro,
    Trigger,
    WriteReg,
    WriteWmem,
)

from ..ir.compiled_stream import SOURCE_END, SOURCE_START
from ..table_param import TableRawParam
from .delay import DelayRegAuto
from .pluse_reg import PulseByReg

_WAVE_FIELDS = ("freq", "phase", "env", "gain", "length", "conf")
# QICK's closing shell never increments these fields.
_UNSTEPPED = ("env", "conf")


def native_loop_sweeps(prog: QickProgramV2, name: str) -> dict[str, object]:
    """Read a named loop's resolved QICK register and waveform start/step words.

    Call after QICK preprocess resolves sweeps. The returned ``registers`` map
    is keyed by hardware register; ``waves`` uses WMEM addresses and indexes
    in frequency, phase, envelope, gain, length and configuration order.
    Non-swept fields and fields not changed by this loop are omitted.
    """
    return {
        "registers": {
            reg.full_addr(): {
                "start": int(reg.init.start),
                "step": int(steps[name]["step"]),
            }
            for reg in prog.reg_dict.values()
            if isinstance(reg.init, QickRawParam)
            and (steps := reg.init.steps) is not None
            and name in steps
        },
        "waves": {
            int(prog.wave2idx[wave.name]): {
                _WAVE_FIELDS.index(sweep.par): {
                    "start": int(sweep.start),
                    "step": int(steps[name]["step"]),
                }
                for sweep in wave.sweeps()
                if (steps := sweep.steps) is not None and name in steps
            }
            for wave in prog.waves
            if any(
                sweep.steps is not None and name in sweep.steps
                for sweep in wave.sweeps()
            )
        },
    }


def writes_wave_memory(macro: Macro) -> bool:
    """Return whether this macro, apart from macros it contains, may write WMEM.

    A macro class from outside QICK and this package is opaque until it expands,
    so it counts as a possible writer.
    """
    if type(macro).__module__.partition(".")[0] not in ("qick", "zcu_tools"):
        return True
    if isinstance(macro, AsmInst):
        return macro.inst["CMD"] == "WMEM_WR" or "WW" in macro.inst
    return isinstance(macro, WriteWmem)


def _rotated_table(prog, values: Sequence[int]) -> int:
    """Return the DMEM offset of values rotated by one row, sharing equal tables.

    Only for tables the compiler reads at loop ends. Author data allocated with
    add_dmem is never shared because its owner may rewrite it.
    """
    rotated = tuple((v + 2**31) % 2**32 - 2**31 for v in (*values[1:], values[0]))
    if rotated not in prog.loop_table_offsets:
        prog.loop_table_offsets[rotated] = prog.add_dmem(rotated)
    return prog.loop_table_offsets[rotated]


class SourcePulse(Pulse):
    """Native Pulse with a diagnostic source_name around its full expansion.

    All normal QICK Pulse fields retain their meaning. source_name is the
    explicit tag or native:pulse:<ordinal>, allocated by the program at call
    time. Inheriting Pulse preserves native timing and Timeline adapters.
    """

    def translate(self, prog) -> None:
        prog.record_meta(type=SOURCE_START, name=self.source_name)
        super().translate(prog)
        prog.record_meta(type=SOURCE_END, name=self.source_name)


class MarkedOpenLoop(OpenLoop):
    """Keep QICK loop discovery and emit pre-optimization native loop records.

    Inherited fields name and n are QICK loop name and positive trip count.
    native=True means QICK instructions own the loop shell; the optimizer must
    not rebuild it from these records. Counter references resolve at translate.
    LOOP_START sweeps maps resolved register addresses and WMEM word/field
    indexes (freq, phase, env, gain, length, conf = 0..5) to integer start/step
    words; step is per iteration of this loop. Definitions come from resolved
    QICK sweeps, not their instruction expansions. tables maps WMEM word/field
    indexes to rotated DMEM word offsets discovered from TableRawParam fields.
    Evenly spaced table fields appear in sweeps instead, except in two cases.
    QICK never increments env or conf, and where the body may rewrite WMEM only
    a table load restores the word.
    Equal tables may share one offset.
    register_tables maps resolved register addresses to rotated DMEM offsets
    and ordered integer values. Those registers are discovered after time
    consumers preprocess. Both kinds advance in the native closing shell.
    """

    def preprocess(self, prog) -> None:
        super().preprocess(prog)
        self.tables: dict[int, dict[int, int]] = {}
        for wave in prog.waves:
            fields: dict[int, int] = {}
            for field, par in enumerate(_WAVE_FIELDS):
                raw = getattr(wave, par)
                if not isinstance(raw, TableRawParam) or raw.loop != self.name:
                    continue
                raw.to_steps(prog.loop_dict)
                step = raw.even_step
                needs_step = step != 0 and par in _UNSTEPPED
                if step is None or needs_step or prog.body_writes_waves:
                    fields[field] = _rotated_table(prog, raw.values)
                elif step:
                    # QICK finds the field through par and keeps steps on the
                    # parameter, which the author may have used elsewhere too.
                    own = copy(raw)
                    own.par = par
                    own.steps = {self.name: {"step": step, "span": step * (self.n - 1)}}
                    setattr(wave, par, own)
            if fields:
                self.tables[int(prog.wave2idx[wave.name])] = fields
        prog.loop_wave_tables[self.name] = self.tables
        if self.tables:
            prog.add_reg(name="scratch", allow_reuse=True)

    def translate(self, prog) -> None:
        prog.record_meta(
            type="LOOP_START",
            name=self.name,
            info={
                "n": self.n,
                "range_hint": None,
                "native": True,
                "tables": self.tables,
                "register_tables": prog.loop_register_tables.get(self.name, {}),
                "sweeps": native_loop_sweeps(prog, self.name),
            },
            regs={"counter_reg": self.name},
        )
        super().translate(prog)
        prog.record_meta(type="LOOP_BODY_START", name=self.name, info={"native": True})


def _load_table_word(prog, counter: str, offset: int, destination: str) -> None:
    """Read the rotated table row at counter + offset through QICK scratch."""
    scratch = prog.reg_dict["scratch"].full_addr()
    AsmInst(
        inst={
            "CMD": "REG_WR",
            "DST": scratch,
            "SRC": "op",
            "OP": f"{counter} + #{offset}",
        },
        addr_inc=1,
    ).translate(prog)
    ReadDmem(dst=destination, addr="scratch").translate(prog)


class MarkedCloseLoop(CloseLoop):
    """Close the current QICK loop, retaining sweep updates and counter resets.

    All native loop records carry native=True. BODY_END precedes table loads,
    QICK sweep updates and the backedge; END follows the complete closing shell.
    Tables advance even when no branch played the wave. Their rotated final
    row restores the first word before the next outer iteration.
    """

    def preprocess(self, prog) -> None:
        """Discover time-register tables after body allocation and validate loops."""
        super().preprocess(prog)
        # Time registers are allocated by body preprocess, after OpenLoop.
        for reg in list(prog.reg_dict.values()):
            raw = reg.init
            if not isinstance(raw, TableRawParam):
                continue
            tables = prog.loop_register_tables.setdefault(raw.loop, {})
            address = reg.full_addr()
            if address not in tables:
                raw.to_steps(prog.loop_dict)
                tables[address] = {
                    "offset": _rotated_table(prog, raw.values),
                    "values": raw.values,
                }
                prog.add_reg(name="scratch", allow_reuse=True)

    def translate(self, prog) -> None:
        name, _count = prog.loop_stack[-1]
        prog.record_meta(type="LOOP_BODY_END", name=name, info={"native": True})
        counter = prog.reg_dict[name].full_addr()
        for address, definition in prog.loop_register_tables.get(name, {}).items():
            _load_table_word(prog, counter, definition["offset"], address)
        for address, fields in prog.loop_wave_tables.get(name, {}).items():
            wave_name = prog.waves[address].name
            for field, offset in fields.items():
                # The address is dead after the read, so reuse QICK scratch for the value.
                _load_table_word(prog, counter, offset, "scratch")
                ReadWmem(name=wave_name).translate(prog)
                WriteReg(dst="w_" + _WAVE_FIELDS[field], src="scratch").translate(prog)
                WriteWmem(name=wave_name).translate(prog)
        super().translate(prog)
        prog.record_meta(type="LOOP_END", name=name, info={"native": True})


# Exact types that read the registers of their converted times and never write
# them. A subclass may do anything in preprocess, so it keeps its own registers.
TIME_READERS = frozenset(
    {Delay, DelayRegAuto, Pulse, SourcePulse, PulseByReg, ConfigReadout, Trigger}
)


def bind_output_time(source: TimedMacro, register: str) -> None:
    """Give this occurrence's QICK expansion its resolved output register.

    Only for built-in playback whose start the timeline already converted.
    The timeline owns the matching time query, not a second QICK conversion.
    """
    source.t_regs["t"] = register


def playback_length(prog: QickProgramV2, source: Pulse) -> float | QickParam:
    """Resolve a managed pulse in us, enforcing QICK Pulse's declaration checks.

    QICK preprocess combines these checks with timestamp arithmetic that
    cannot add two sweeps containing a table. Leave waveform decoding to QICK.
    """
    if source.name not in prog.pulses:
        raise RuntimeError(
            f"trying to play pulse {source.name}, but it hasn't been defined"
        )
    pulse = prog.pulses[source.name]
    if pulse.gen_chs is None or source.ch not in pulse.gen_chs:
        raise RuntimeError(
            f"trying to play pulse {source.name} on generator {source.ch}, "
            f"but the pulse was only defined for gens {pulse.gen_chs}"
        )
    return pulse.get_length()


def time_occurrence[T: TimedMacro](source: T) -> T:
    """Bind QICK time conversion and subclass preprocessing to one emission."""
    # QICK macros are SimpleNamespaces. copy.copy would call the subclass
    # constructor with no arguments, which author macros need not support.
    occurrence = TimedMacro.__new__(type(source))
    vars(occurrence).update(vars(source))
    # For a subclass with slots, Python returns (namespace, slot values).
    state = object.__getstate__(source)
    if isinstance(state, tuple):
        for name, value in state[1].items():
            object.__setattr__(occurrence, name, value)
    occurrence.t_params = {}
    occurrence.t_regs = {}
    return occurrence


class SharedTimeMacro(TimedMacro):
    """Run one macro of TIME_READERS with its swept times in shared registers."""

    def __init__(self, source: TimedMacro):
        super().__init__(tag=getattr(source, "tag", None))
        self.source = source

    def __repr__(self) -> str:
        return repr(self.source)

    def preprocess(self, prog) -> None:
        self.sums = prog.preprocess_time_reader(self.source)

    def translate(self, prog) -> None:
        for macro in [*self.sums, self.source]:
            macro.translate(prog)

    def list_time_params(self) -> list[str]:
        return self.source.list_time_params()

    def get_time_param(self, name: str) -> QickParam:
        return self.source.get_time_param(name)
