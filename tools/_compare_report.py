"""Event records of one algorithm comparison, and the tables derived from them.

compare_algorithms appends one JSON line per event while it measures. Every table
comes from that file alone, so an interrupted run can still be shown.
"""

from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from statistics import median
from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter

ACCURACY_LIMIT = 2e-3
"""Largest accepted density error of a qualified result (ADR-0096)."""

CLOSE_RATIO = 0.1
"""Relative time difference that repeated runs of one version can also produce."""

Backend = Literal["auto", "cpu", "opencl"]

RefusalStatus = Literal["not_candidate", "guard_or_precondition"]
"""not_candidate: no segment suits the algorithm. guard_or_precondition: it was
offered a segment but its accuracy guard or precondition refused."""


class Version(BaseModel):
    """One checkout to measure, with its Git state when the run started."""

    name: str
    checkout: Path
    commit: str
    dirty: bool
    """Whether git status listed uncommitted changes."""
    backend: Backend = "auto"


class RunStarted(BaseModel):
    """First line of every file: what the run was asked to measure."""

    event: Literal["start"] = "start"
    started_at: str
    versions: list[Version]
    """The first version is the baseline for ratios and differences."""
    scenes: list[str]
    families: list[str]
    rounds: int
    timeout_s: float
    """Wall-clock limit of each single evolve."""
    workers: int
    budget: float
    """Error allowance passed to evolve."""
    thread_settings: dict[str, str | None]
    argv: list[str]


class ProcessStarted(BaseModel):
    """A version's process is ready. A timeout replaces it, giving another line."""

    event: Literal["process"] = "process"
    version: str
    pid: int
    library: Path
    """The zcu_tools file that the process imported."""


class Work(BaseModel):
    """What one algorithm did in one evolve, as reported by the simulator."""

    rows: int
    prepare_cpu_s: float
    apply_cpu_s: float


class EvolveResult(BaseModel):
    """Time, accuracy and route facts of one finished evolve."""

    wall_s: float
    cpu_s: float
    """CPU seconds of the whole process, all threads included."""
    error: float
    """Largest absolute density difference from the reference."""
    work: dict[str, Work]
    """By algorithm; empty without telemetry."""
    guard_failed: dict[str, int]
    """Segments that ran despite a failed accuracy guard; only for family default."""


class FirstEvolve(EvolveResult):
    """The first evolve of a session: route facts and accuracy, never a timing sample."""

    event: Literal["first"] = "first"
    scene: str
    version: str
    family: str
    difference: float | None
    """Largest absolute density difference from the first version. None for the
    first version itself, or when that version has no result."""


class Sample(BaseModel):
    """One timed evolve after the warmups, without route telemetry."""

    event: Literal["sample"] = "sample"
    scene: str
    version: str
    family: str
    round: int
    wall_s: float
    cpu_s: float
    """CPU seconds of the whole process, all threads included."""
    error: float


class Stopped(BaseModel):
    """This version will not be measured further for this scene and algorithm."""

    event: Literal["stopped"] = "stopped"
    scene: str
    version: str
    family: str
    status: RefusalStatus | Literal["timeout"]
    reason: str


class RunEnded(BaseModel):
    """Last line of a complete run."""

    event: Literal["end"] = "end"


Record = Annotated[
    RunStarted | ProcessStarted | FirstEvolve | Sample | Stopped | RunEnded,
    Field(discriminator="event"),
]
_RECORD: TypeAdapter[Record] = TypeAdapter(Record)


class _Verdict(StrEnum):
    """Result of one cell, with the text that the tables show."""

    QUALIFIED = "合格"
    OVER_LIMIT = "超過上限"
    NOT_CANDIDATE = "不適用"
    REFUSED = "精度檢查或前提不符"
    TIMEOUT = "逾時"
    UNMEASURED = "未量"


_STOPPED = {
    "not_candidate": _Verdict.NOT_CANDIDATE,
    "guard_or_precondition": _Verdict.REFUSED,
    "timeout": _Verdict.TIMEOUT,
}


def read_run(path: Path) -> list[Record]:
    """Read a run file. A last line cut off by a kill is dropped.

    Raise ValueError for a file that does not begin with a start event, and for
    any other invalid line (ValidationError).
    """
    complete, _, _ = path.read_text(encoding="utf-8").rpartition("\n")
    records = [_RECORD.validate_json(line) for line in complete.splitlines()]
    if not records or not isinstance(records[0], RunStarted):
        raise ValueError(f"{path} does not begin with a start event")
    return records


class _Cell:
    """Everything measured for one scene, version and algorithm."""

    def __init__(self) -> None:
        self.first: FirstEvolve | None = None
        self.samples: list[Sample] = []
        self.stopped: Stopped | None = None

    @property
    def error(self) -> float | None:
        records = [*self.samples, *([self.first] if self.first else [])]
        return max((record.error for record in records), default=None)

    @property
    def wall_s(self) -> float | None:
        return median(s.wall_s for s in self.samples) if self.samples else None

    @property
    def verdict(self) -> _Verdict:
        if self.stopped is not None:
            return _STOPPED[self.stopped.status]
        if self.error is None or not self.samples:
            return _Verdict.UNMEASURED
        if self.error > ACCURACY_LIMIT:
            return _Verdict.OVER_LIMIT
        return _Verdict.QUALIFIED

    def ratio(self, baseline: "_Cell") -> float | None:
        """Return the median over rounds of this time divided by the baseline's.

        A round counts only when both versions finished the same number of samples.
        """
        ratios = []
        for number in sorted({sample.round for sample in self.samples}):
            own = [s.wall_s for s in self.samples if s.round == number]
            other = [s.wall_s for s in baseline.samples if s.round == number]
            if len(own) == len(other):
                ratios.append(sum(own) / sum(other))
        return median(ratios) if ratios else None


_Cells = Mapping[tuple[str, str, str], _Cell]
"""Keyed by scene, version name and family."""


def render(records: Sequence[Record]) -> str:
    """Return the Markdown report of a run read by read_run, complete or not.

    Each scene gets one table of versions and algorithms. Several scenes add a
    table of scenes and a table of algorithms.
    """
    start = records[0]
    if not isinstance(start, RunStarted):
        raise ValueError("records must begin with a start event")
    cells = {
        (scene, version.name, family): _Cell()
        for scene in start.scenes
        for version in start.versions
        for family in start.families
    }
    for record in records:
        if isinstance(record, FirstEvolve | Sample | Stopped):
            cell = cells[record.scene, record.version, record.family]
            if isinstance(record, FirstEvolve):
                cell.first = record
            elif isinstance(record, Sample):
                cell.samples.append(record)
            else:
                cell.stopped = record

    lines = _header(start)
    if not isinstance(records[-1], RunEnded):
        lines += ["", "**未完成：這次執行中途停止，表中只有已量到的部分。**"]
    measured = [
        scene
        for scene in start.scenes
        if any(
            cell.first or cell.stopped for key, cell in cells.items() if key[0] == scene
        )
    ]
    for scene in measured:
        lines += ["", f"## {scene}", "", *_scene_table(start, scene, cells)]
    if left := [scene for scene in start.scenes if scene not in measured]:
        lines += ["", f"還沒量的場景：{'、'.join(left)}"]
    if len(measured) > 1:
        lines += ["", "## 各場景最快的算法", "", *_scenes_table(start, measured, cells)]
        lines += ["", "## 各算法的表現", "", *_families_table(start, measured, cells)]
    return "\n".join(lines)


def _header(start: RunStarted) -> list[str]:
    lines = ["# 模擬器算法比較", ""]
    for version in start.versions:
        dirty = "，有未提交的改動" if version.dirty else ""
        lines.append(
            f"- {version.name}：`{version.commit[:9]}`{dirty}，"
            f"backend {version.backend}，{version.checkout}"
        )
    lines.append(
        f"- {start.started_at} 開始，{start.rounds} 輪，worker {start.workers}，"
        f"誤差預算 {start.budget:g}，誤差上限 {ACCURACY_LIMIT:g}"
    )
    return lines


def _fastest(cells: _Cells, scene: str, version: str) -> dict[str, float]:
    """Return the wall seconds of qualified algorithms, fastest first."""
    times = {
        family: cell.wall_s
        for (a_scene, a_version, family), cell in cells.items()
        if (a_scene, a_version) == (scene, version)
        and cell.verdict is _Verdict.QUALIFIED
        and cell.wall_s is not None
    }
    return dict(sorted(times.items(), key=lambda item: item[1]))


def _scene_table(start: RunStarted, scene: str, cells: _Cells) -> list[str]:
    names = [version.name for version in start.versions]
    inapplicable = [
        family
        for family in start.families
        if all(
            cells[scene, name, family].verdict is _Verdict.NOT_CANDIDATE
            for name in names
        )
    ]
    headings = ["版本", "算法", "判定", "誤差", "暖跑 ms", "CPU ms", "比最快合格者慢"]
    if len(names) > 1:
        headings += [f"和「{names[0]}」比", "數值差"]
    headings.append("準備＋演化 CPU ms")

    rows, notes, close = [], [], False
    for family in start.families:
        if family in inapplicable:
            continue
        for name in names:
            cell = cells[scene, name, family]
            qualified = _fastest(cells, scene, name)
            row = [name, family, cell.verdict, _error(cell.error)]
            row.append(_ms(cell.wall_s))
            row.append(
                _ms(median(s.cpu_s for s in cell.samples) if cell.samples else None)
            )
            if family in qualified:
                slower = qualified[family] / next(iter(qualified.values()))
                row.append("最快" if slower == 1 else _times(slower))
            else:
                row.append("")
            if len(names) > 1:
                ratio = (
                    None
                    if name == names[0]
                    else cell.ratio(cells[scene, names[0], family])
                )
                close |= ratio is not None and abs(ratio - 1) <= CLOSE_RATIO
                row.append("" if ratio is None else _times(ratio))
                row.append(_error(cell.first.difference if cell.first else None))
            row.append(_work(cell.first, family))
            rows.append(row)
            if cell.stopped is not None:
                reason = cell.stopped.reason.partition("\n")[0]
                notes.append(f"- {name} `{family}` {cell.verdict}：{reason}")
            elif cell.first is not None and cell.first.guard_failed:
                failed = "、".join(
                    f"{k} {n} 段" for k, n in cell.first.guard_failed.items()
                )
                notes.append(
                    f"- {name} `{family}` 有精度檢查沒過仍照跑的區段：{failed}"
                )
    lines = _table(headings, rows, text_columns=3) if rows else []
    if notes:
        lines += ["", *notes]
    if inapplicable:
        lines += ["", f"不適用：{'、'.join(inapplicable)}"]
    if close:
        lines += [
            "",
            f"有版本的差別在 {CLOSE_RATIO:.0%} 以內。先把同一版給兩次，看這台機器本身的波動多大。",
        ]
    return lines


def _scenes_table(start: RunStarted, scenes: list[str], cells: _Cells) -> list[str]:
    names = [version.name for version in start.versions]
    best = {
        (scene, name): _fastest(cells, scene, name)
        for scene in scenes
        for name in names
    }

    def slowest(scene: str) -> float:
        return max(next(iter(best[scene, name].values()), 0.0) for name in names)

    rows = []
    for scene in sorted(scenes, key=slowest, reverse=True):
        for name in names:
            ranked = list(best[scene, name].items())
            over = [
                family
                for family in start.families
                if cells[scene, name, family].verdict is _Verdict.OVER_LIMIT
            ]
            rows.append(
                [
                    scene,
                    name,
                    ranked[0][0] if ranked else "無",
                    _ms(ranked[0][1]) if ranked else "",
                    f"{ranked[1][0]} {_times(ranked[1][1] / ranked[0][1])}"
                    if len(ranked) > 1
                    else "無",
                    "、".join(over) or "無",
                ]
            )
    return _table(
        ["場景", "版本", "最快", "暖跑 ms", "第二名", "超過上限"], rows, text_columns=3
    )


def _families_table(start: RunStarted, scenes: list[str], cells: _Cells) -> list[str]:
    rows = []
    for family in start.families:
        for version in start.versions:
            if not any(cells[scene, version.name, family].samples for scene in scenes):
                continue
            slower = {}
            for scene in scenes:
                qualified = _fastest(cells, scene, version.name)
                if family in qualified:
                    slower[scene] = qualified[family] / next(iter(qualified.values()))
            wins = [
                scene for scene, ratio in slower.items() if ratio <= 1 + CLOSE_RATIO
            ]
            others = sorted(
                (ratio, scene) for scene, ratio in slower.items() if scene not in wins
            )
            rows.append(
                [
                    family,
                    version.name,
                    str(len(slower)),
                    f"{len(wins)}：{'、'.join(wins)}" if wins else "無",
                    f"{_times(others[0][0])} {others[0][1]}" if others else "無",
                    f"{_times(others[-1][0])} {others[-1][1]}" if others else "無",
                ]
            )
    headings = ["算法", "版本", "合格場景數", f"最快或差 {CLOSE_RATIO:.0%} 以內"]
    return _table([*headings, "其餘最接近", "其餘最慢"], rows, text_columns=2)


def _table(headings: list[str], rows: list[list[str]], text_columns: int) -> list[str]:
    """Return Markdown lines; columns after the first text_columns align right."""
    rule = ["---"] * text_columns + ["---:"] * (len(headings) - text_columns)
    return ["| " + " | ".join(cells) + " |" for cells in (headings, rule, *rows)]


def _error(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.1e}" if value else "0"


def _ms(seconds: float | None) -> str:
    if seconds is None:
        return ""
    value = seconds * 1e3
    return f"{value:.0f}" if value >= 1000 else f"{value:.4g}"


def _times(ratio: float) -> str:
    return f"×{ratio:.0f}" if ratio >= 100 else f"×{ratio:#.3g}"


def _work(first: FirstEvolve | None, family: str) -> str:
    """Describe thread CPU per algorithm; name it only when the simulator chose."""
    if first is None:
        return ""
    return "、".join(
        f"{'' if name == family else name + ' '}"
        f"{_ms(work.prepare_cpu_s)}＋{_ms(work.apply_cpu_s)}"
        for name, work in first.work.items()
    )
