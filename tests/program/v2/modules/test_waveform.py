from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError
from qick import QickConfig
from qick.asm_v2 import QickProgramV2
from zcu_tools.cfg_model import ArbWaveformCfg as CoreArbWaveformCfg
from zcu_tools.cfg_model import CfgValidationContext
from zcu_tools.cfg_model import DragWaveformCfg as CoreDragWaveformCfg
from zcu_tools.cfg_model import FlatTopWaveformCfg as CoreFlatTopWaveformCfg
from zcu_tools.core.waveform_format import WaveformFormatError
from zcu_tools.program.v2.modules.waveform import (
    ArbWaveform,
    ArbWaveformCfg,
    ConstWaveform,
    ConstWaveformCfg,
    CosineWaveform,
    CosineWaveformCfg,
    DragWaveform,
    DragWaveformCfg,
    EnvelopeWaveformCfg,
    FlatTopWaveform,
    FlatTopWaveformCfg,
    GaussWaveform,
    GaussWaveformCfg,
    WaveformCfgFactory,
)
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase, ArbWaveformError


def test_independent_envelope_fields_declare_their_selected_shapes(mock_prog):
    class Pair(BaseModel):
        first: EnvelopeWaveformCfg
        second: EnvelopeWaveformCfg

    pair = Pair.model_validate(
        {
            "first": {"style": "cosine", "length": 0.12},
            "second": {"style": "gauss", "length": 0.21, "sigma": 0.035},
        }
    )
    pair.first.build("first").create(mock_prog, 0)
    pair.second.build("second").create(mock_prog, 1)
    assert [event.kwargs for event in mock_prog.events_of("asm")] == [
        {"op": "add_cosine", "ch": 0, "name": "first", "length": 0.12},
        {
            "op": "add_gauss",
            "ch": 1,
            "name": "second",
            "length": 0.21,
            "sigma": 0.035,
        },
    ]


def test_waveform_cfg_namespace_builds_nested_flat_top(tmp_path):
    cfg = FlatTopWaveform.Cfg(
        length=1.0,
        raise_waveform=GaussWaveform.Cfg(length=0.2, sigma=0.05),
    )
    assert cfg.build("envelope").length == 1.0
    assert ConstWaveform.Cfg(length=0.3).build("const").length == 0.3
    assert CosineWaveform.Cfg(length=0.4).build("cosine").length == 0.4
    assert (
        DragWaveform.Cfg(length=0.5, sigma=0.1, delta=1.0, alpha=0.2)
        .build("drag")
        .length
        == 0.5
    )
    arb = ArbWaveform.Cfg(data="demo", path=_asset(tmp_path))
    assert arb.build("arb").length == 2.0


def _asset(
    tmp_path: Path,
    *,
    idata: object = (0.0, 1.0, 0.0),
    qdata: object = (0.0, 0.0, 0.0),
    recipe_json: str | None = None,
) -> str:
    path = tmp_path / "demo.npz"
    if recipe_json is None:
        np.savez(path, idata=np.asarray(idata), qdata=np.asarray(qdata), time=[0, 1, 2])
    else:
        np.savez(
            path,
            idata=np.asarray(idata),
            qdata=np.asarray(qdata),
            time=[0, 1, 2],
            recipe_json=np.array(recipe_json),
        )
    return path.resolve().as_posix()


def test_waveform_build_dispatch_const():
    wf = ConstWaveformCfg(length=1.0).build("n")
    assert isinstance(wf, ConstWaveform)
    assert wf.length == 1.0
    assert wf.name == "n"


def test_waveform_build_dispatch_gauss():
    wf = GaussWaveformCfg(length=1.0, sigma=0.2).build("g")
    assert isinstance(wf, GaussWaveform)


def test_waveform_build_dispatch_cosine():
    wf = CosineWaveformCfg(length=1.0).build("c")
    assert isinstance(wf, CosineWaveform)


def test_waveform_build_dispatch_drag_arb_and_flat_top(tmp_path: Path):
    drag = DragWaveformCfg(length=1.0, sigma=0.2, delta=0.1, alpha=0.0).build("d")
    arb = ArbWaveformCfg(data="demo", path=_asset(tmp_path)).build("a")
    flat_top = FlatTopWaveformCfg(
        length=1.0,
        raise_waveform=GaussWaveformCfg(length=0.2, sigma=0.05),
    ).build("f")

    assert isinstance(drag, DragWaveform)
    assert isinstance(arb, ArbWaveform)
    assert isinstance(flat_top, FlatTopWaveform)
    assert isinstance(flat_top.raise_waveform, GaussWaveform)


def test_drag_length_updates_match_before_and_after_conversion() -> None:
    core = CoreDragWaveformCfg(length=1.0, sigma=0.2, delta=0.1, alpha=0.0)
    native = WaveformCfgFactory.from_core(core, context=None)
    assert isinstance(native, DragWaveformCfg)

    for source, cfg in (("cfg_model", core), ("program", native)):
        cfg.set_param("length", 2.0)
        assert (cfg.length, cfg.sigma) == pytest.approx((2.0, 0.4)), source

        cfg.set_param("only_length", 1.5)
        assert (cfg.length, cfg.sigma) == pytest.approx((1.5, 0.4)), source


def test_waveform_to_wav_kwargs_and_create_methods(mock_prog) -> None:
    cosine = CosineWaveformCfg(length=1.0).build("cos")
    gauss = GaussWaveformCfg(length=1.2, sigma=0.3).build("gau")
    drag = DragWaveformCfg(length=1.5, sigma=0.4, delta=0.2, alpha=0.1).build("drg")
    const = ConstWaveformCfg(length=2.0).build("cst")

    assert const.to_wav_kwargs() == {"style": "const", "length": 2.0}
    assert cosine.to_wav_kwargs() == {"style": "arb", "envelope": "cos"}
    assert gauss.to_wav_kwargs() == {"style": "arb", "envelope": "gau"}
    assert drag.to_wav_kwargs() == {"style": "arb", "envelope": "drg"}

    cosine.create(mock_prog, 1, even_length=True)
    gauss.create(mock_prog, 2, even_length=True)
    drag.create(mock_prog, 3, even_length=True)
    const.create(mock_prog, 4)

    declarations = sorted(
        (event.kwargs for event in mock_prog.events_of("asm")),
        key=lambda event: event["ch"],
    )
    expected_declarations = [
        {
            "op": "add_cosine",
            "ch": 1,
            "name": "cos",
            "length": 1.0,
            "even_length": True,
        },
        {
            "op": "add_gauss",
            "ch": 2,
            "name": "gau",
            "length": 1.2,
            "sigma": 0.3,
            "even_length": True,
        },
        {
            "op": "add_DRAG",
            "ch": 3,
            "name": "drg",
            "length": 1.5,
            "sigma": 0.4,
            "delta": 0.2,
            "alpha": 0.1,
            "even_length": True,
        },
    ]
    assert len(declarations) == len(expected_declarations)
    for declaration, expected in zip(declarations, expected_declarations, strict=True):
        assert expected.items() <= declaration.items()
        if expected["op"] == "add_DRAG":
            # QICK add_DRAG uses zero detuning when det is omitted.
            assert declaration.get("det", 0) == 0


def test_arb_waveform_make_iqdata_and_create(tmp_path: Path):
    class FakeSoccfg(dict[str, object]):
        def get_maxv(self, ch):
            assert ch == 0
            return 8.0

    prog = MagicMock()
    prog.soccfg = FakeSoccfg({"gens": [{"samps_per_clk": 2}]})
    prog.us2cycles.side_effect = lambda *, gen_ch, us: 2 if us == 2.0 else 3

    cfg = ArbWaveformCfg(
        data="demo",
        path=_asset(tmp_path, idata=[0.0, 0.6, 0.3], qdata=[0.0, -0.8, -0.4]),
    )
    waveform = cfg.build("arb")

    idata, qdata = waveform.make_iqdata(0, prog)
    assert len(idata) == 4
    assert qdata is not None
    assert len(qdata) == 4
    assert np.allclose(idata, np.array([0.0, 2.4, 4.8, 3.6]))
    assert np.allclose(qdata, np.array([0.0, -3.2, -6.4, -4.8]))

    even_idata, even_qdata = waveform.make_iqdata(0, prog, even_length=True)
    assert len(even_idata) == 12
    assert even_qdata is not None
    assert len(even_qdata) == 12

    waveform.create(prog, 0)
    prog.add_envelope.assert_called_once()
    _, kwargs = prog.add_envelope.call_args
    assert kwargs["idata"].shape == (4,)
    assert kwargs["qdata"].shape == (4,)
    assert waveform.to_wav_kwargs() == {"style": "arb", "envelope": "arb"}


def test_arb_waveform_make_iqdata_handles_missing_q_channel(tmp_path: Path):
    class FakeSoccfg(dict[str, object]):
        def get_maxv(self, ch):
            return 4.0

    prog = MagicMock()
    prog.soccfg = FakeSoccfg({"gens": [{"samps_per_clk": 1}]})
    prog.us2cycles.return_value = 3

    waveform = ArbWaveformCfg(data="demo", path=_asset(tmp_path)).build("arb")

    idata, qdata = waveform.make_iqdata(0, prog)

    assert np.allclose(idata, np.array([0.0, 8.0 / 3.0, 8.0 / 3.0]))
    assert qdata is None


def test_arb_waveform_make_iqdata_uses_full_data_duration(
    tmp_path: Path, mock_soccfg: QickConfig
) -> None:
    prog = QickProgramV2(mock_soccfg)
    samples_per_clock = mock_soccfg["gens"][0]["samps_per_clk"]
    maxv = mock_soccfg.get_maxv(0)
    duration = mock_soccfg.cycles2us(4, gen_ch=0)
    path = tmp_path / "long_data.npz"
    np.savez(
        path,
        time=[0, duration / 2, duration],
        idata=[0.0, 0.75, 0.25],
        qdata=[0.0, -0.5, 0.25],
    )
    waveform = ArbWaveformCfg(data="long_data", path=str(path)).build("arb")

    idata, qdata = waveform.make_iqdata(0, prog)

    assert qdata is not None
    assert idata.shape == qdata.shape == (4 * samples_per_clock,)
    # The clock boundaries sample both sides of the reference midpoint.
    np.testing.assert_allclose(idata[::samples_per_clock] / maxv, [0, 0.375, 0.75, 0.5])
    np.testing.assert_allclose(
        qdata[::samples_per_clock] / maxv, [0, -0.25, -0.5, -0.125]
    )


def test_arb_path_controls_length_samples_and_flat_top_with_another_repository(
    tmp_path: Path,
) -> None:
    path = _asset(tmp_path, idata=[0.0, 0.5, 0.0])
    repository = ArbWaveformDatabase(tmp_path / "other")
    repository.save("demo", idata=np.array([0.0, 0.9]), time=np.array([0.0, 9.0]))
    cfg = ArbWaveformCfg(data="demo", path=path)
    assert cfg.length == 2.0
    prog = MagicMock()
    prog.soccfg.get_maxv.return_value = 1.0
    prog.soccfg.__getitem__.return_value = [{"samps_per_clk": 1}]
    prog.us2cycles.return_value = 2
    data, qdata = cfg.build("arb").make_iqdata(0, prog)
    np.testing.assert_allclose(data, [0.0, 0.5])
    assert qdata is None
    flat = FlatTopWaveformCfg(length=5.0, raise_waveform=cfg).build("flat")
    assert flat.to_wav_kwargs().get("length") == 3.0
    # Playback reads the current file; serialization preserves locator values.
    restored = ArbWaveformCfg.model_validate_json(cfg.model_dump_json())
    assert restored.data == "demo" and restored.path == path
    _asset(tmp_path, idata=[0.0, 0.2, 0.0])
    data, _ = restored.build("updated").make_iqdata(0, prog)
    np.testing.assert_allclose(data, [0.0, 0.2])


@pytest.mark.parametrize("flat_top", [False, True])
def test_converted_arb_copy_reads_current_capture_duration_and_iq(
    tmp_path: Path, flat_top: bool
) -> None:
    first = tmp_path / "first"
    repository = ArbWaveformDatabase(first)
    repository.save(
        "demo",
        time=np.array([0.0, 1.0, 2.0]),
        idata=np.array([0.0, 0.3, 0.0]),
        qdata=np.array([0.0, 0.4, 0.0]),
    )
    context = CfgValidationContext(assets=repository.bound_info())
    core = CoreArbWaveformCfg(data="demo")
    source = (
        CoreFlatTopWaveformCfg(length=6.0, raise_waveform=core) if flat_top else core
    )
    copied = deepcopy(WaveformCfgFactory.from_core(source, context=context))
    native = copied.raise_waveform if isinstance(copied, FlatTopWaveformCfg) else copied
    assert isinstance(native, ArbWaveformCfg)
    repository = ArbWaveformDatabase(tmp_path / "second")
    repository.save(
        "demo",
        time=np.array([0.0, 9.0]),
        idata=np.array([0.9, 0.9]),
    )
    prog = MagicMock()
    prog.soccfg.get_maxv.return_value = 1.0
    prog.soccfg.__getitem__.return_value = [{"samps_per_clk": 1}]
    prog.us2cycles.side_effect = lambda *, gen_ch, us: round(us)
    waveform = native.build("captured")
    assert waveform.length == 2.0
    idata, qdata = waveform.make_iqdata(0, prog)
    np.testing.assert_allclose(idata, [0.0, 0.3])
    assert qdata is not None
    np.testing.assert_allclose(qdata, [0.0, 0.4])

    path = first / "demo.npz"
    np.savez(path, time=[0, 2, 4], idata=[0, 0.6, 0], qdata=[0, 0.8, 0])
    assert waveform.length == 4.0
    idata, qdata = waveform.make_iqdata(0, prog, even_length=flat_top)
    np.testing.assert_allclose(idata, [0.0, 0.3, 0.6, 0.3])
    assert qdata is not None
    np.testing.assert_allclose(qdata, [0.0, 0.4, 0.8, 0.4])
    if isinstance(copied, FlatTopWaveformCfg):
        assert copied.build("flat").to_wav_kwargs().get("length") == 2.0

    path.unlink()
    with pytest.raises(FileNotFoundError):
        _ = waveform.length
    with pytest.raises(FileNotFoundError):
        waveform.make_iqdata(0, prog)
    np.savez(path, time=[0, 1], idata=[0, 2], qdata=[0, 0])
    with pytest.raises(WaveformFormatError):
        _ = waveform.length
    with pytest.raises(WaveformFormatError):
        waveform.make_iqdata(0, prog)


@pytest.mark.parametrize(
    "path",
    [
        "",
        "relative.npz",
        "C:/foreign/demo.npz" if Path("/").is_absolute() else "/foreign/demo.npz",
    ],
)
def test_native_arb_rejects_nonlocal_or_relative_paths(path: str) -> None:
    with pytest.raises(ValidationError):
        ArbWaveformCfg.model_validate({"data": "demo", "path": path})


def test_native_arb_requires_path_and_propagates_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        ArbWaveformCfg.model_validate({"data": "demo"})
    cfg = ArbWaveformCfg(data="demo", path=(tmp_path / "absent.npz").as_posix())
    with pytest.raises(FileNotFoundError):
        _ = cfg.length


def test_native_arb_plays_samples_without_interpreting_formula_recipe(
    tmp_path: Path,
) -> None:
    cfg = ArbWaveformCfg(
        data="demo", path=_asset(tmp_path, recipe_json='{"future_recipe": true}')
    )
    assert cfg.length == 2.0


def test_native_arb_retains_codec_failure_instead_of_empty_samples(
    tmp_path: Path,
) -> None:
    cfg = ArbWaveformCfg(data="demo", path=_asset(tmp_path, idata=[0.0, 2.0, 0.0]))
    with pytest.raises(WaveformFormatError) as error:
        _ = cfg.length
    assert error.value.reason == "amplitude_out_of_range"


@pytest.mark.parametrize("style", ["arb", "flat_top"])
def test_waveform_factory_converts_core_using_explicit_asset_path(
    tmp_path: Path, style: str
) -> None:
    path = _asset(tmp_path)
    context = CfgValidationContext(assets=ArbWaveformDatabase.info_at(tmp_path))
    core = CoreArbWaveformCfg(data="demo")
    source = (
        core
        if style == "arb"
        else CoreFlatTopWaveformCfg(length=5.0, raise_waveform=core)
    )
    converted = WaveformCfgFactory.from_core(source, context=context)
    native = (
        converted.raise_waveform
        if isinstance(converted, FlatTopWaveformCfg)
        else converted
    )
    assert isinstance(native, ArbWaveformCfg)
    assert native.path == path and native.data == "demo"
    assert core.has_asset_binding is False


@pytest.mark.parametrize("context", [None, CfgValidationContext()])
def test_waveform_factory_requires_assets_instead_of_global_fallback(
    context: CfgValidationContext | None,
) -> None:
    with pytest.raises(ValueError, match="assets"):
        WaveformCfgFactory.from_core(CoreArbWaveformCfg(data="demo"), context=context)


def test_waveform_factory_propagates_missing_asset(tmp_path: Path) -> None:
    context = CfgValidationContext(assets=ArbWaveformDatabase.info_at(tmp_path))
    with pytest.raises(ArbWaveformError) as error:
        WaveformCfgFactory.from_core(
            CoreArbWaveformCfg(data="missing"), context=context
        )
    assert error.value.reason == "data_key_not_found"


def test_flat_top_waveform_create_and_kwargs():
    prog = MagicMock()
    waveform = FlatTopWaveformCfg(
        length=1.0,
        raise_waveform=GaussWaveformCfg(length=0.2, sigma=0.05),
    ).build("ft")

    waveform.create(prog, 1, marker="flat")
    assert waveform.to_wav_kwargs() == {
        "style": "flat_top",
        "envelope": "ft",
        "length": 0.8,
    }
    prog.add_gauss.assert_called_once_with(
        1,
        "ft",
        sigma=0.05,
        length=0.2,
        even_length=True,
        marker="flat",
    )
