"""Numerical requests and owner-side freshness for J3's page previews."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from zcu_tools.analysis.fluxdep.twotone_detect import (
    Source2Scan,
    SourceDetection,
    SourcePoints,
    TwoToneDetection,
    TwoToneDetectorParams,
    TwoToneInputs,
    TwoToneSignal,
    detect_source1,
    detect_source2,
    detect_twotone,
    twotone_signal,
    twotone_source2_scan,
)

TwoToneStage = Literal["signal", "scan", "source1", "source2", "merged"]


@dataclass(frozen=True)
class TwoTonePreviewResults:
    """Stage outputs; a None field means that stage was not requested or is unavailable.

    source1 and source2 provide applied criteria and points. With merged set,
    those points are the merge survivors; otherwise they are standalone.
    scan is the score grid without peak scoring, and signal is the preprocessed
    magnitude and window geometry.
    """

    signal: TwoToneSignal | None = None
    scan: Source2Scan | None = None
    source1: SourceDetection | None = None
    source2: SourceDetection | None = None
    merged: TwoToneDetection | None = None

    @property
    def source1_candidates(self) -> SourcePoints | None:
        """Return pre-merge source-1 points, or None without a source-1 result."""
        if self.merged is not None:
            return self.merged.source1_candidates
        return self.source1.points if self.source1 is not None else None

    @property
    def source2_candidates(self) -> SourcePoints | None:
        """Return pre-merge source-2 points, or None without a source-2 result."""
        if self.merged is not None:
            return self.merged.source2_candidates
        return self.source2.points if self.source2 is not None else None


@dataclass(frozen=True)
class TwoTonePreviewRequest:
    """Callable worker job for one captured spectrum and committed parameter set.

    stages names the missing outputs; merged requests the entire detector in one
    call. Call off the owner loop; numerical failures propagate to the submitter.
    """

    inputs: TwoToneInputs
    params: TwoToneDetectorParams
    stages: frozenset[TwoToneStage]

    def __call__(self) -> TwoTonePreviewResults:
        """Compute the requested stage outputs without accessing Qt or Session."""
        inputs, params, stages = self.inputs, self.params, self.stages
        if "merged" in stages:
            return TwoTonePreviewResults(merged=detect_twotone(inputs, params))
        return TwoTonePreviewResults(
            signal=twotone_signal(inputs, params) if "signal" in stages else None,
            scan=twotone_source2_scan(inputs, params) if "scan" in stages else None,
            source1=detect_source1(inputs, params) if "source1" in stages else None,
            source2=detect_source2(inputs, params) if "source2" in stages else None,
        )

    def supersedes(self, pending: TwoTonePreviewRequest) -> bool:
        """Return True if pending has different settings or missing stages."""
        return self.params != pending.params or self.stages != pending.stages


@dataclass
class _Latest[T]:
    params: TwoToneDetectorParams | None = None
    value: T | None = None

    def read(self, params: TwoToneDetectorParams) -> T | None:
        return self.value if self.params == params else None

    def update(self, params: TwoToneDetectorParams, value: T | None) -> None:
        if value is not None:
            self.params, self.value = params, value


@dataclass
class TwoTonePreviewCache:
    """Owner-loop store of the most recent delivered values.

    Only the complete committed settings determine freshness here. The analysis
    cache owns reuse across different settings. Retain stale backgrounds only
    for the pending backdrop.
    """

    _signal: _Latest[TwoToneSignal] = field(init=False, default_factory=_Latest)
    _scan: _Latest[Source2Scan] = field(init=False, default_factory=_Latest)
    _source1: _Latest[SourceDetection] = field(init=False, default_factory=_Latest)
    _source2: _Latest[SourceDetection] = field(init=False, default_factory=_Latest)
    _merged: _Latest[TwoToneDetection] = field(init=False, default_factory=_Latest)

    def current(self, params: TwoToneDetectorParams) -> TwoTonePreviewResults:
        """Read the delivered outputs that still match the given parameters."""
        merged = self._merged.read(params)
        if merged is not None:
            # Later standalone requests may have overwritten the latest background.
            return TwoTonePreviewResults(
                signal=merged.signal,
                scan=merged.scan,
                source1=merged.source1,
                source2=merged.source2,
                merged=merged,
            )
        return TwoTonePreviewResults(
            signal=self._signal.read(params),
            scan=self._scan.read(params),
            source1=self._source1.read(params),
            source2=self._source2.read(params),
        )

    def previous_background(self) -> tuple[TwoToneSignal | None, Source2Scan | None]:
        """Return last signal and scan, even stale, for a pending backdrop."""
        return self._signal.value, self._scan.value

    def accept(
        self, params: TwoToneDetectorParams, result: TwoTonePreviewResults
    ) -> None:
        """Store a non-superseded worker delivery without evicting unrelated outputs."""
        merged = result.merged
        self._signal.update(params, merged.signal if merged else result.signal)
        self._scan.update(params, merged.scan if merged else result.scan)
        self._source1.update(params, result.source1)
        self._source2.update(params, result.source2)
        self._merged.update(params, result.merged)
