"""Numerical requests and owner-side freshness for J3's page previews."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

from zcu_tools.analysis.fluxdep.twotone_detect import (
    Source2Scan,
    SourceDetection,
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


def _key(stage: TwoToneStage, params: TwoToneDetectorParams) -> object:
    # Use requested settings; the analysis cache owns effective/rounded keys.
    match stage:
        case "signal":
            return params.signal
        case "scan":
            source = params.source2
            return (
                params.signal,
                source.clip,
                source.max_slope_mhz_per_trace,
                source.smoothing_sigma_mhz,
            )
        case "source1":
            return params.signal, params.source1
        case "source2":
            return params.signal, params.source2
        case "merged":
            return params


@dataclass(frozen=True)
class TwoTonePreviewResults:
    """Stage outputs; a None field means that stage was not requested or is unavailable.

    source1 and source2 contain standalone points; merged contains the full
    detection including both post-merge sources. scan is the score grid without
    peak scoring, and signal is the preprocessed magnitude and window geometry.
    """

    signal: TwoToneSignal | None = None
    scan: Source2Scan | None = None
    source1: SourceDetection | None = None
    source2: SourceDetection | None = None
    merged: TwoToneDetection | None = None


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
        """Return True if pending cannot satisfy these same missing stage keys."""
        return self.stages != pending.stages or any(
            _key(stage, self.params) != _key(stage, pending.params)
            for stage in self.stages
        )


@dataclass
class _Latest[T]:
    stage: TwoToneStage
    key: object = None
    value: T | None = None

    def read(self, params: TwoToneDetectorParams) -> T | None:
        return self.value if self.key == _key(self.stage, params) else None

    def update(self, params: TwoToneDetectorParams, value: T | None) -> None:
        if value is not None:
            self.key, self.value = _key(self.stage, params), value


@dataclass
class TwoTonePreviewCache:
    """Owner-loop store of the most recent delivered value of each stage.

    Keys exclude selection and tool state. Retain old values for the pending
    backdrop, but count only matching keys toward readiness or current points.
    """

    _signal: _Latest[TwoToneSignal] = field(
        init=False, default_factory=lambda: _Latest("signal")
    )
    _scan: _Latest[Source2Scan] = field(
        init=False, default_factory=lambda: _Latest("scan")
    )
    _source1: _Latest[SourceDetection] = field(
        init=False, default_factory=lambda: _Latest("source1")
    )
    _source2: _Latest[SourceDetection] = field(
        init=False, default_factory=lambda: _Latest("source2")
    )
    _merged: _Latest[TwoToneDetection] = field(
        init=False, default_factory=lambda: _Latest("merged")
    )

    def current(self, params: TwoToneDetectorParams) -> TwoTonePreviewResults:
        """Read the delivered outputs that still match the given parameters."""
        return TwoTonePreviewResults(
            signal=self._signal.read(params),
            scan=self._scan.read(params),
            source1=self._source1.read(params),
            source2=self._source2.read(params),
            merged=self._merged.read(params),
        )

    def previous_background(self) -> tuple[TwoToneSignal | None, Source2Scan | None]:
        """Return last signal and scan, even stale, for a pending backdrop."""
        return self._signal.value, self._scan.value

    def accept(
        self, params: TwoToneDetectorParams, result: TwoTonePreviewResults
    ) -> None:
        """Store a non-superseded worker delivery without evicting unrelated outputs."""
        merged = result.merged
        if merged is not None:
            result = TwoTonePreviewResults(
                signal=merged.signal,
                scan=merged.scan,
                source1=merged.source1,
                source2=replace(merged.source2, points=merged.source2_candidates),
                merged=merged,
            )
        self._signal.update(params, result.signal)
        self._scan.update(params, result.scan)
        self._source1.update(params, result.source1)
        self._source2.update(params, result.source2)
        self._merged.update(params, result.merged)
