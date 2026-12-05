"""Fixed-capture CZ gate seeds and Run-sourced writeback proposals."""

from collections.abc import Sequence

from zcu_tools.cfg_model import CZGateSpec, Slot
from zcu_tools.gui.app.measure.adapter import ModuleWriteback, ParameterWriteback
from zcu_tools.gui.form_adapter import FormContext
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.program.v2 import CZGate, ModuleCfgFactory

from .paired_qubits import CapturedQubits

_GATE_SLOT = "$coupler.module.cz"
_GATE_TARGET = "$coupler.gates.cz"


def captured_cz_gate(ctx: FormContext, qubits: CapturedQubits) -> Slot:
    """Seed the CZ gate from the fixed Open/Defaults capture.

    qubits must come from captured_qubits(ctx, require_coupler=True).
    Return a reference-only slot; if unset or dangling, Form leaves the
    required gate input blank. A bound slot must hold a CZ gate whose names
    match the captured Qubit1 and Qubit2 positions. A mismatch raises
    ValueError with the position, actual name and expected binding. Missing
    capture, incompatible family and invalid source data also raise.
    """
    parameters = ctx.parameters
    if parameters is None or qubits.coupler is None:
        raise ValueError("CZ gate requires a fixed capture with $coupler bound")
    if ctx.has(_GATE_SLOT):
        gate = parameters.library.module_spec(parameters.library_key(_GATE_SLOT))
        if not isinstance(gate, CZGateSpec):
            raise ValueError(f"{_GATE_SLOT} must provide a gate/cz, got {gate.type!r}")
        for position, actual, expected in (
            ("qubit1", gate.qubit1, qubits.qubit1),
            ("qubit2", gate.qubit2, qubits.qubit2),
        ):
            if actual != expected:
                raise ValueError(
                    f"{_GATE_SLOT}: {position} names {actual!r}; "
                    f"expected ${position}={expected!r}"
                )
    return Slot(_GATE_SLOT)


def cz_gate_writeback_items(
    gate: CZGate.Cfg,
    parameters: DocumentSetCapture,
    *,
    description: str,
    field_updates: Sequence[tuple[str, float]] = (),
) -> tuple[ModuleWriteback, ParameterWriteback]:
    """Propose the Run's gate at $coupler.gates.cz and select it via $coupler.module.cz.

    gate is the native cfg actually played by this Run or restored from its
    record. field_updates replaces named Spec fields with fitted scalars in
    their working units (e.g. ("pulse_qubit2.phase", 120.0), in degrees).
    Other fields are retained, including corrections. Both child pulses are
    written inline; their source library keys are not retained. File-backed
    arb waveforms retain their logical data keys, not their playback paths.
    description labels the gate row. parameters resolves the coupler alias from
    the same Run/Load capture. Source, path and Spec validation failures
    propagate. Nothing is applied and neither input is modified.
    """
    spec = ModuleCfgFactory.to_spec(gate, field_updates=field_updates)
    return (
        ModuleWriteback(
            target_name=_GATE_TARGET, description=description, proposal=spec
        ),
        ParameterWriteback(
            target_name=_GATE_SLOT,
            description="Select CZ gate for downstream experiments",
            proposed_value=parameters.library_key(_GATE_TARGET),
        ),
    )
