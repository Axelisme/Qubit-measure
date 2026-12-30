"""Synthetic saved runs on disk, shared by the results index, browser and RPC cases."""

import json
from collections.abc import Mapping
from pathlib import Path

from qtpy.QtCore import QBuffer, QIODevice
from qtpy.QtGui import QColor, QImage
from zcu_tools.datafile import Container, ContainerAttrs, JsonObject, save

CFG: JsonObject = {
    "values": {
        "readout": {"frequency": 5100.0, "tone": "Q2"},
        "deep": {"level": {"branch": {"leaf": "bounded"}}},
        "long": "x" * 240,
    },
    "cfg_type": "synthetic.history.ReadoutCfg",
    "schema_version": "7.3",
}
SUMMARY: JsonObject = {"tones": [{"name": "Q2", "freq": 5100.0}]}


def png(colour: str, width: int = 400, height: int = 220) -> bytes:
    """Encode one plain-coloured picture."""
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor(colour))
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    assert image.save(buffer, "PNG")
    return bytes(buffer.data().data())


def write_native(run: Path, **docs: JsonObject) -> Path:
    """Replace run's data.h5 by one with exactly these documents; return its path."""
    data = run / "data.h5"
    data.unlink(missing_ok=True)
    save(data, Container({}, docs, {}, ContainerAttrs("4.0", "synthetic", None, {})))
    return data


def save_run(
    root: Path,
    entry: str,
    name: str,
    *,
    point: str | None = "p1",
    experiment: str = "mux/readout",
    started_at: str = "2026-10-21T01:00:00+00:00",
    figures: Mapping[str, bytes] | None = None,
    summary: JsonObject | None = None,
) -> Path:
    """Save Database/entry/runs/name with metadata, CFG, figures and one analysis."""
    run = root / "Database" / entry / "runs" / name
    for member, content in (figures or {}).items():
        (run / "figures").mkdir(parents=True, exist_ok=True)
        (run / "figures" / member).write_bytes(content)
    (run / "analysis").mkdir(parents=True)
    document = {"summary": SUMMARY if summary is None else summary}
    (run / "analysis" / "analysis.json").write_text(
        json.dumps({**document, "parameters": {"n_iter": 12}}), encoding="utf-8"
    )
    metadata: JsonObject = {
        "run_id": name,
        "experiment": experiment,
        "started_at": started_at,
        "snapshot": {"entry_name": entry, "point": point, "roles": {"qubit": "Q1"}},
    }
    write_native(run, metadata=metadata, cfg=CFG)
    return run
