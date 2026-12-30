"""What an adapter returns for its declared Guide files."""

from pathlib import Path

import pytest
from zcu_tools.gui.app.measure.adapter import Guide

from tests.gui.app.measure._offline_app import experiment


def test_a_guide_is_the_file_as_written_with_its_directory_and_schematic(
    tmp_path: Path,
) -> None:
    source = tmp_path / "guide.md"
    text = "# 自由章節\n\n測量 café，$f_q$。\n\n![pulse](pulse.png)\n"
    source.write_text(text, encoding="utf-8")
    schematic = tmp_path / "not-created.png"
    guide = experiment(guide=Guide(markdown=source, schematic=schematic)).guide()
    assert guide.markdown == text
    assert (guide.resource_dir, guide.schematic) == (tmp_path, schematic)


def test_an_unwritten_guide_says_so_and_an_unreadable_one_raises(
    tmp_path: Path,
) -> None:
    unwritten = experiment().guide()
    assert unwritten.markdown == "(no guide written yet)"
    assert unwritten.resource_dir is None and unwritten.schematic is None
    with pytest.raises(FileNotFoundError):
        experiment(guide=Guide(markdown=tmp_path / "missing.md")).guide()
    foreign = tmp_path / "foreign.md"
    foreign.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="foreign.md is not UTF-8"):
        experiment(guide=Guide(markdown=foreign)).guide()
