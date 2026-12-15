"""Exercise session persistence through Controller and the shared v3 contract."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.onetone import OneTonePickState
from zcu_tools.analysis.fluxdep.twotone import TwoTonePickResult
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.state import FluxDepState
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepAlignment,
    FluxdepSession,
    FluxdepSpectrum,
    load_fluxdep_session,
    save_fluxdep_session,
)

from tests.gui.app.fluxdep._interactive_runtime import InteractiveQueue


def test_open_replaces_work_and_keeps_notebook_points_on_unusable_traces(
    tmp_path: Path,
) -> None:
    source = "/offline/run/R38/data.h5"
    values = np.array([3.0, 2.0, 1.0])
    freqs = np.array([5.0, 4.0])
    signals = np.array([[1, 2], [np.nan, 3], [3, 4]], dtype=np.complex128)
    mask = np.array([[True, True], [False, True], [True, False]])
    points = NativePoints(dev_values=np.array([2.0]), freqs=np.array([4.0]))
    picker = OneTonePickState(threshold=0.85, peak_indices=(1,))
    scan = FluxdepSpectrum(
        spec_type="OneTone",
        device="coil",
        unit="mA",
        dev_values=values,
        freqs_ghz=freqs,
        signals=signals,
        points=points,
        onetone=picker,
        region_mask=mask,
    )
    old = str(tmp_path / "old.h5")
    notebook = str(tmp_path / "notebook.h5")
    save_fluxdep_session(old, FluxdepSession(spectrums={"old": scan}))
    save_fluxdep_session(notebook, FluxdepSession(spectrums={source: scan}))
    ctrl = Controller(FluxDepState())
    ctrl.open_session(old)
    ctrl.open_session(notebook)
    assert ctrl.list_spectrums() == [source]
    (row,) = ctrl.spectrum_rows()
    assert (row.stage, row.point_count) == ("loaded", 1)

    invalid = tmp_path / "invalid.h5"
    invalid.write_text("not HDF5")
    with pytest.raises(OSError, match="signature"):
        ctrl.open_session(str(invalid))
    assert ctrl.list_spectrums() == [source]

    copy = str(tmp_path / "copy.h5")
    assert ctrl.save_session(copy) == copy
    restored = load_fluxdep_session(copy).spectrums[source]
    np.testing.assert_array_equal(restored.dev_values, values)
    np.testing.assert_array_equal(restored.freqs_ghz, freqs)
    np.testing.assert_array_equal(restored.signals, signals)
    np.testing.assert_array_equal(restored.region_mask, mask)
    assert restored.onetone == picker
    assert restored.alignment is None
    assert restored.points is not None
    np.testing.assert_array_equal(restored.points["dev_values"], [2.0])
    np.testing.assert_array_equal(restored.points["freqs"], [4.0])


def test_open_keeps_follower_values_until_submitting_source_alignment(tmp_path: Path) -> None:
    anchor = "/offline/first/R38/data.h5"
    follower = "/offline/second/R38/data.h5"
    independent = FluxdepAlignment(half=1.0, integer=0.0, period=-2.0)
    followed = FluxdepAlignment(half=2.0, integer=1.0, period=2.0, source=anchor)
    scan = FluxdepSpectrum(
        spec_type="TwoTone",
        device="coil",
        unit="mA",
        dev_values=np.array([0., 1., 2.]),
        freqs_ghz=np.array([4., 5.]),
        signals=np.ones((3, 2), dtype=np.complex128),
        alignment=independent,
        points=NativePoints(dev_values=np.array([]), freqs=np.array([])),
    )
    incoming = str(tmp_path / "notebook.h5")
    save_fluxdep_session(
        incoming, FluxdepSession(spectrums={
            anchor: scan,
            follower: replace(scan, alignment=followed, flux_jump=True),
        }),
    )
    ctrl = Controller(FluxDepState())
    ctrl.open_session(incoming)
    assert [(row.name, row.stage, row.point_count) for row in ctrl.spectrum_rows()] == [
        (anchor, "sampled", 0), (follower, "sampled", 0),
    ]
    ctrl.interactive.begin_line_pick(follower)
    output = str(tmp_path / "saved.h5")
    saved = load_fluxdep_session(ctrl.save_session(output)).spectrums
    assert saved[anchor].alignment == independent
    assert saved[follower].alignment == followed
    assert saved[follower].flux_jump
    assert saved[follower].points is not None

    ctrl.set_alignment(anchor, 4.0, 2.0)
    updated = load_fluxdep_session(ctrl.save_session(output, replace=True)).spectrums
    assert updated[follower].alignment == FluxdepAlignment(
        half=4.0, integer=2.0, period=4.0, source=anchor,
    )


def test_late_sample_cannot_publish_to_reopened_spectrum_with_the_same_name(
    tmp_path: Path,
) -> None:
    source = "/offline/R38/data.h5"
    scan = FluxdepSpectrum(
        spec_type="TwoTone", device="coil", unit="mA", dev_values=np.arange(5.),
        freqs_ghz=np.linspace(4., 5., 23), signals=np.ones((5, 23), dtype=complex),
    )
    older = str(tmp_path / "old.h5")
    newer = str(tmp_path / "new.h5")
    save_fluxdep_session(older, FluxdepSession(spectrums={source: scan}))
    scan = replace(scan, points=NativePoints(dev_values=np.array([]), freqs=np.array([])))
    save_fluxdep_session(newer, FluxdepSession(spectrums={source: scan}))

    jobs = InteractiveQueue()
    ctrl = Controller(FluxDepState(), interactive_background=jobs.submit)
    ctrl.open_session(older)
    ctrl.interactive.begin_twotone_pick(source)
    (pending,) = jobs.jobs
    ctrl.open_session(newer)
    pending.on_done(TwoTonePickResult(np.array([1.]), np.array([4.5])))
    assert not ctrl.interactive.computing()
    assert not ctrl.spectrum_rows()[0].point_count
    assert ctrl.interactive.inspect(source) is None
