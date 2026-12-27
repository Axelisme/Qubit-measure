"""Form parts that use calibrated modules as they are and show them read-only.

A Form factory runs again for every Open, Refresh and Defaults, so modules
resolved here always come from the sources the operator last loaded.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import JsonValue, create_model
from zcu_tools.cfg_model import (
    Centroid3Classifier,
    CircleClassifier,
    ConfigBase,
    Expr,
    FieldMeta,
    FormNode,
    LinearClassifier,
    ModuleCfgFactory,
    Slot,
)
from zcu_tools.device.fake import FakeDeviceInfo
from zcu_tools.device.yoko import YOKOGS200Info
from zcu_tools.gui.form import FormEnv, FormPath
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.gui.session.parameters import DocumentSetCapture, ModuleSlotError
from zcu_tools.program.v2 import Pulse
from zcu_tools.program.v2.modules import ModuleCfgFactory as NativeModuleCfgFactory
from zcu_tools.program.v2.modules import MuxReadout

from zcu_lab.v2.support.measure.flux_defaults import qubit_flux_initial_values
from zcu_lab.v2.support.measure.mux_forms import mux_relax_delay
from zcu_lab.v2.support.measure.paired_qubits import CapturedQubits
from zcu_lab.v2.support.paired_counts import (
    qubit_confusions,
    validate_classified_tones,
    validate_qubit_tones,
)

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


def classified_pair_readout(
    parameters: DocumentSetCapture, qubits: CapturedQubits
) -> CalibratedModule[MuxReadout.Cfg]:
    """Resolve $mux.module.readout for a pair using any two readout classifiers.

    Return cfg=None with the reason if the binding, selected calibrations or
    a saved confusion matrix is unusable. A missing matrix is allowed.
    """
    readout = mux_readout(parameters)
    if readout.cfg is None:
        return readout
    try:
        validate_classified_tones(
            readout.cfg, qubits.qubit1_tone, qubits.qubit2_tone, check_tables=True
        )
    except ValueError as exc:
        return CalibratedModule(None, str(exc))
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


def tone_text(
    name: str,
    readout: MuxReadout.Cfg | None,
    position: int,
    *,
    show_readout_classes: bool = False,
) -> str:
    """Describe the qubit and tone; include non-circle calibrations on request."""
    text = f"{name} · readout tone {position}"
    if readout is None:
        return text
    tone = readout.tones[position]
    text += f" ({tone.label or 'unnamed'}) · {tone.freq:.4f} MHz · ADC {tone.ro_ch}"
    if isinstance(tone.classifier, CircleClassifier):
        matrix = "no" if tone.classifier.confusion_matrix is None else "with"
        text += f" · circle radius {tone.classifier.radius:.4g}, {matrix} 3×3 matrix"
    elif show_readout_classes and isinstance(tone.classifier, LinearClassifier):
        matrix = "no" if tone.classifier.confusion_matrix is None else "with"
        text += f" · linear, {matrix} 2×2 matrix"
    elif show_readout_classes and isinstance(tone.classifier, Centroid3Classifier):
        text += " · centroid3, with 3×3 matrix"
    return text


def pair_relax_delay(ctx: FormContext, qubits: CapturedQubits) -> Expr | float | None:
    """Return the starting Relaxation wait (µs) of an entry without its own herald.

    It is 1 µs if $mux.module.reset holds a reset or mux herald. Otherwise it is
    five times the longer T₁, with the same fallback and invalid values as
    mux_relax_delay.
    """
    if ctx.has(_RESET_SLOT):
        return 1.0
    return mux_relax_delay(ctx, (qubits.qubit1, qubits.qubit2))


@dataclass(frozen=True)
class ResolvedRow:
    """One read-only line of a CalibratedPairForm.

    label names it for the operator and text is the line shown. folded puts it
    under Resolved configuration; False shows it below the inputs at all times.
    """

    label: str
    text: str
    folded: bool = True


def coupler_source_row(ctx: FormContext) -> ResolvedRow:
    """Show the value of the coupler's DC source, which a bias scan does not restore.

    It is the value last read before the Form was opened or refreshed, in the
    source's own unit. Without $coupler.flux_dev, or if that source is not
    connected, the text says so. ctx must hold parameters that bind $coupler.
    """
    if ctx.parameters is None:
        raise ValueError("The coupler source needs a parameter capture")
    name = ctx.parameters.lookup("$coupler.flux_dev").value
    if name is None:
        text = "the coupler has no DC source"
    else:
        info = ctx.devices.get(str(name))
        if isinstance(info, (FakeDeviceInfo, YOKOGS200Info)):
            text = f"{name} at {info.value:.6g} {info.value_unit} when last read"
        else:
            text = f"{name} is not connected"
    return ResolvedRow("DC source value", text, folded=False)


def seed_coupler_bias(
    env: FormEnv, defaults: dict[str, JsonValue]
) -> dict[str, JsonValue]:
    """Return defaults with a coupler bias scan from integer to half flux.

    Pass it as initial_values to a CalibratedPairForm whose cfg has the fields
    dc_device, dc_unit and dc. They start at the coupler's DC source and its unit,
    with 10% margins around the two fluxes. Without a flux calibration the
    endpoints stay blank.
    """
    seed = qubit_flux_initial_values(env, {}, component="$coupler")
    return defaults | {
        "dc_device": seed["flux_dev"],
        "dc_unit": seed["flux_unit"],
        "dc": seed["flux"],
    }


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

    def rows(self, *, show_readout_classes: bool = False) -> dict[str, ResolvedRow]:
        """Describe qubits, pulses and readout; include non-circle calibrations on request."""
        qubits, readout = self._qubits, self.readout.cfg
        return {
            "qubit1": ResolvedRow(
                "Qubit1",
                tone_text(
                    qubits.qubit1,
                    readout,
                    qubits.qubit1_tone,
                    show_readout_classes=show_readout_classes,
                ),
            ),
            "qubit2": ResolvedRow(
                "Qubit2",
                tone_text(
                    qubits.qubit2,
                    readout,
                    qubits.qubit2_tone,
                    show_readout_classes=show_readout_classes,
                ),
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
    rows maps new field names to the read-only lines, folded or below the inputs.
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
                    str,
                    FieldMeta(
                        label=row.label,
                        group="Resolved configuration" if row.folded else None,
                        readonly=True,
                    ),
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
