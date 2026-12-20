"""Form parts that use calibrated modules as they are and show them read-only.

A Form factory runs again for every Open, Refresh and Defaults, so modules
resolved here always come from the sources the operator last loaded.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import JsonValue, create_model
from zcu_tools.cfg_model import (
    CircleClassifier,
    ConfigBase,
    FieldMeta,
    FormNode,
    ModuleCfgFactory,
    Slot,
)
from zcu_tools.gui.form import FormEnv, FormPath
from zcu_tools.gui.form_adapter import Form
from zcu_tools.gui.session.parameters import DocumentSetCapture, ModuleSlotError
from zcu_tools.program.v2 import Pulse
from zcu_tools.program.v2.modules import ModuleCfgFactory as NativeModuleCfgFactory
from zcu_tools.program.v2.modules import MuxReadout

from zcu_lab.v2.support.measure.paired_qubits import CapturedQubits
from zcu_lab.v2.support.paired_counts import qubit_confusions, validate_qubit_tones

_RESET_SLOT = "$mux.module.reset"

PairPulse = Literal["x90_qubit1", "x180_qubit1", "x90_qubit2", "x180_qubit2"]
# Experiment cfg field: operator label and calibration slot.
_PAIR_PULSES: Mapping[PairPulse, tuple[str, str]] = {
    "x90_qubit1": ("Qubit1 Xπ/2", "$qubit1.module.x90"),
    "x180_qubit1": ("Qubit1 Xπ", "$qubit1.module.x180"),
    "x90_qubit2": ("Qubit2 Xπ/2", "$qubit2.module.x90"),
    "x180_qubit2": ("Qubit2 Xπ", "$qubit2.module.x180"),
}


@dataclass(frozen=True)
class CalibratedModule[M: Pulse.Cfg | MuxReadout.Cfg]:
    """One calibrated module, or why it cannot be used.

    cfg is the detached native module, or None if it is missing or invalid.
    text is one line for the operator: the settings, or what to calibrate.
    """

    cfg: M | None
    text: str


def calibrated_pulse(
    parameters: DocumentSetCapture, slot: str
) -> CalibratedModule[Pulse.Cfg]:
    """Read the pulse bound to a module slot such as $qubit1.module.x90.

    An unset or dangling slot, or an entry that is not a valid pulse, gives
    cfg=None with the reason. Waveform file errors propagate.
    """
    try:
        key, cfg = _resolve(parameters, slot, Pulse.Cfg)
    except (ModuleSlotError, ValueError) as exc:
        return CalibratedModule(None, f"{exc}")
    return CalibratedModule(
        cfg,
        f"{key} · generator {cfg.ch} · {cfg.freq:.4f} MHz · gain {cfg.gain:.4g} · "
        f"{cfg.waveform.style} {cfg.waveform.length:.4g} µs",
    )


def calibrated_readout(
    parameters: DocumentSetCapture, qubits: CapturedQubits
) -> CalibratedModule[MuxReadout.Cfg]:
    """Read the full $mux.module.readout and check both qubits' classifiers.

    Both tones need a circle classifier with a radius. An unset slot, another
    module type, a missing classifier or a 3×3 matrix that cannot be inverted
    gives cfg=None with the reason.
    """
    readout = mux_readout(parameters)
    if readout.cfg is None:
        return readout
    tones = (qubits.qubit1_tone, qubits.qubit2_tone)
    try:
        validate_qubit_tones(readout.cfg, *tones)
        # Rejects a matrix that cannot be inverted.
        qubit_confusions(readout.cfg, *tones)
    except ValueError as exc:
        return CalibratedModule(None, f"{exc}")
    return readout


def mux_readout(parameters: DocumentSetCapture) -> CalibratedModule[MuxReadout.Cfg]:
    """Read the full $mux.module.readout, whose tones may lack classifiers.

    An unset slot or another module type gives cfg=None with the reason.
    """
    try:
        key, cfg = _resolve(parameters, "$mux.module.readout", MuxReadout.Cfg)
    except (ModuleSlotError, ValueError) as exc:
        return CalibratedModule(None, f"{exc}")
    return CalibratedModule(
        cfg,
        f"{key} · generator {cfg.gen_ch} · pulse {cfg.length:.4g} µs · "
        f"ADC window {cfg.ro_length:.4g} µs from {cfg.trig_offset:.4g} µs · "
        f"wait {cfg.post_delay:.4g} µs",
    )


def _resolve[M: Pulse.Cfg | MuxReadout.Cfg](
    parameters: DocumentSetCapture, slot: str, family: type[M]
) -> tuple[str, M]:
    key = parameters.library_key(slot)
    context = parameters.library.validation_context()
    core = ModuleCfgFactory.from_raw(key, context=context)
    native = NativeModuleCfgFactory.from_core(core, context=context)
    if not isinstance(native, family):
        raise ValueError(f"{slot}: {key} is a {core.type}, not the expected module")
    return key, native


def tone_text(name: str, readout: MuxReadout.Cfg | None, position: int) -> str:
    """Describe a qubit component, its zero-based readout tone and classifier."""
    text = f"{name} · readout tone {position}"
    if readout is None:
        return text
    tone = readout.tones[position]
    text += f" ({tone.label or 'unnamed'}) · {tone.freq:.4f} MHz · ADC {tone.ro_ch}"
    if isinstance(tone.classifier, CircleClassifier):
        matrix = "no" if tone.classifier.confusion_matrix is None else "with"
        text += f" · circle radius {tone.classifier.radius:.4g}, {matrix} 3×3 matrix"
    return text


@dataclass(frozen=True)
class ResolvedRow:
    """One read-only line: the operator's label for it and the text shown."""

    label: str
    text: str


class PairCalibrations:
    """The single-qubit pulses and mux readout that a two-qubit Form plays as saved.

    pulses holds the requested pulses by their cfg field name. readout is the
    full mux readout. Either may lack a cfg, which missing() reports.
    """

    def __init__(
        self,
        parameters: DocumentSetCapture,
        qubits: CapturedQubits,
        pulses: Iterable[PairPulse],
        readout: CalibratedModule[MuxReadout.Cfg],
    ) -> None:
        """Read each requested pulse once from this capture."""
        self._qubits = qubits
        self.pulses: Mapping[PairPulse, CalibratedModule[Pulse.Cfg]] = {
            name: calibrated_pulse(parameters, _PAIR_PULSES[name][1]) for name in pulses
        }
        self.readout = readout

    def rows(self) -> dict[str, ResolvedRow]:
        """Describe both qubits, the pulses and the readout for CalibratedPairForm."""
        qubits, readout = self._qubits, self.readout.cfg
        return {
            "qubit1": ResolvedRow(
                "Qubit1", tone_text(qubits.qubit1, readout, qubits.qubit1_tone)
            ),
            "qubit2": ResolvedRow(
                "Qubit2", tone_text(qubits.qubit2, readout, qubits.qubit2_tone)
            ),
            **{
                name: ResolvedRow(_PAIR_PULSES[name][0], pulse.text)
                for name, pulse in self.pulses.items()
            },
            "readout": ResolvedRow("Mux readout", self.readout.text),
        }

    def missing(self, played: Iterable[PairPulse]) -> dict[FormPath, str]:
        """Say at its row why each played pulse or the readout cannot be used.

        An empty result means that all of them have a cfg.
        """
        problems: dict[FormPath, str] = {
            (name,): f"{_PAIR_PULSES[name][0]}: {self.pulses[name].text}"
            for name in played
            if self.pulses[name].cfg is None
        }
        if self.readout.cfg is None:
            problems[("readout",)] = f"Mux readout: {self.readout.text}"
        return problems


class CalibratedPairForm[C: ConfigBase](Form[C]):
    """Short form with a mux Reset and a folded, read-only Resolved configuration.

    core_cfg must declare an optional reset field. It starts from
    $mux.module.reset and stays blank when that slot is unset. A slot naming a
    missing library entry raises ModuleSlotError instead of meaning no reset.
    rows maps new field names to the lines shown under Resolved configuration.
    Refresh replaces their text and keeps the operator's input. initial_values
    works as in Form, but its defaults omit the rows.
    """

    def __init__(
        self,
        core_cfg: type[C],
        tree: Mapping[str, FormNode],
        *,
        parameters: DocumentSetCapture,
        rows: Mapping[str, ResolvedRow],
        initial_values: Callable[[FormEnv, dict[str, JsonValue]], dict[str, JsonValue]]
        | None = None,
    ) -> None:
        """Add the rows to core_cfg and the Reset slot to tree, then build the Form."""
        # create_model declares each (annotation, default) pair as Any.
        fields: dict[str, Any] = {
            name: (
                Annotated[
                    Literal[row.text],
                    FieldMeta(label=row.label, group="Resolved configuration"),
                ],
                row.text,
            )
            for name, row in rows.items()
        }
        if parameters.lookup(_RESET_SLOT).value is not None:
            parameters.library_key(_RESET_SLOT)  # Raises if the entry is missing.

        def without_rows(
            env: FormEnv, defaults: dict[str, JsonValue]
        ) -> dict[str, JsonValue]:
            # Stored text would count as input and reject the text after Refresh.
            inputs = {name: v for name, v in defaults.items() if name not in rows}
            return inputs if initial_values is None else initial_values(env, inputs)

        super().__init__(
            create_model(core_cfg.__name__, __base__=core_cfg, **fields),
            {"reset": Slot(_RESET_SLOT), **tree},
            initial_values=without_rows,
        )
