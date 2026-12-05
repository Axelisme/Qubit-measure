"""Canonical arbitrary waveform API and scope binding. See waveform_assets.md."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from typing_extensions import TypedDict

from zcu_tools.cfg_model import WaveformAssetInfo
from zcu_tools.core.waveform_format import WaveformSamples

from ._fast_drag_waveform import fast_drag_formula_recipe, register_fast_drag_asset
from ._waveform_data import (
    MAX_ARB_WAVEFORM_SAMPLES,
    ArbWaveformData,
    ArbWaveformError,
    ArbWaveformInfo,
    ArbWaveformListEntry,
    ArbWaveformPreview,
    FormulaValidationResult,
    prepare_preview_series,
    validate_payload,
)
from ._waveform_formula import (
    ARB_WAVEFORM_RENDER_SAMPLES_PER_US,
    FormulaRecipe,
    FormulaSegment,
    render_formula_recipe,
)
from ._waveform_npz import NpzDestinationExistsError, load_npz, write_npz

_DATA_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

type ArbPublishStatus = Literal["created", "existing"]
"""A newly installed NPZ or an unchanged asset with identical samples."""

type ArbAssetUpdateStatus = Literal["absent", "identical", "different"]
"""The stored asset is missing, matches the proposed time/I/Q, or differs."""


class ArbSampleSummary(TypedDict, closed=True):
    """Number of time samples and the final reference time in microseconds."""

    sample_count: int
    duration_us: float


def arb_sample_summary(samples: WaveformSamples) -> ArbSampleSummary:
    """Summarize reference time for previews and receipts without storing arrays."""
    return {
        "sample_count": int(samples.time.size),
        "duration_us": float(samples.time[-1]),
    }


class ArbWaveformDatabase:
    """Single-file waveform repository bound to one asset directory.

    root accepts a string or Path naming the asset directory, not the entry
    root. Construction creates it and propagates filesystem errors. Each
    instance owns its root for its lifetime; operations never select a global
    repository. Keys, payloads and collisions raise ArbWaveformError; raw
    filesystem write errors propagate. Reads validate current NPZ bytes and
    report missing/invalid assets or read failures as ArbWaveformError.
    """

    def __init__(self, root: str | Path) -> None:
        """Bind and create root, propagating filesystem failures."""
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    def bound_info(self) -> WaveformAssetInfo:
        """Bind reads to this instance's absolute asset directory.

        path_for() checks existence without loading bytes. duration() and
        samples() load current bytes on every call and propagate ArbWaveformError
        for missing keys, invalid archives or I/O failures. No data is cached.
        """
        return self.info_at(self._root)

    @staticmethod
    def info_at(directory: Path) -> WaveformAssetInfo:
        """Bind asset reads to an explicit directory without selecting a repository.

        directory is the asset folder, not the entry's database root. Binding
        resolves it to an absolute path but creates no directory and reads no
        archive. Later duration/samples calls load current bytes and propagate
        ArbWaveformError for missing/invalid assets or I/O failure.
        """
        return _BoundWaveformAssetInfo(directory.resolve())

    def path_for(self, data_key: str) -> Path:
        """Return this repository's absolute key path without requiring a file.

        Invalid key grammar raises ArbWaveformError. Native conversion uses
        WaveformAssetInfo.path_for instead, which also checks file existence.
        """
        return _asset_path(self._root, data_key)

    def exists(self, data_key: str) -> bool:
        return self.path_for(data_key).exists()

    def list(self) -> list[str]:
        """List all available data keys without opening each archive."""
        return self.list_keys_at(self._root)

    @staticmethod
    def list_keys_at(directory: Path) -> list[str]:
        """List keys in an asset directory without creating it or opening archives.

        An absent directory has no keys. Other filesystem failures propagate.
        """
        return [
            entry.data_key for entry in ArbWaveformDatabase._list_entries(directory)
        ]

    def list_entries(self) -> list[ArbWaveformListEntry]:
        """List cheap directory entries without opening each `.npz` payload."""
        return self._list_entries(self._root)

    @staticmethod
    def _list_entries(directory: Path) -> list[ArbWaveformListEntry]:
        try:
            paths = list(directory.iterdir())
        except FileNotFoundError:
            return []
        entries: list[ArbWaveformListEntry] = []
        for path in paths:
            data_key = path.stem
            if path.suffix != ".npz" or not _DATA_KEY_RE.fullmatch(data_key):
                continue
            stat = path.stat()
            entries.append(
                ArbWaveformListEntry(
                    data_key=data_key, mtime=stat.st_mtime, file_size=stat.st_size
                )
            )
        return sorted(entries, key=lambda item: item.data_key)

    def load(self, data_key: str) -> ArbWaveformData:
        return _load_asset(self.path_for(data_key))

    def get(
        self, name: str
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64]]:
        """Read isolated 1D (I, Q, time) arrays, with time in microseconds.

        Q is None for zero Q; missing/invalid assets or I/O raise ArbWaveformError.
        """
        samples = self.bound_info().samples(name)
        return samples.idata, samples.qdata, samples.time

    def load_recipe(self, data_key: str) -> FormulaRecipe | None:
        return self.load(data_key).recipe

    def inspect(self, data_key: str) -> ArbWaveformInfo:
        path = self.path_for(data_key)
        data = _load_asset(path)
        stat = path.stat()
        return ArbWaveformInfo(
            data_key=data_key,
            duration=data.duration,
            sample_count=int(data.time.size),
            has_q=data.has_q,
            peak_abs=data.peak_abs,
            has_recipe=data.recipe is not None,
            mtime=stat.st_mtime,
            file_size=stat.st_size,
            recipe=data.recipe,
        )

    def save(
        self,
        name: str,
        idata: ArrayLike,
        time: ArrayLike,
        qdata: ArrayLike | None = None,
    ) -> None:
        """Overwrite a named raw asset with normalized I/Q arrays and time in us.

        Arrays must be finite, one-dimensional and equal in length. Time starts
        at zero and increases strictly; I/Q magnitude cannot exceed one. Omitted
        qdata becomes zeros. This writes no recipe and returns None.
        ArbWaveformError reports an invalid key or payload; I/O errors propagate.
        For an explicit collision policy, use import_data instead.
        """
        qdata_save = np.zeros_like(idata) if qdata is None else qdata
        self.import_data(name, idata=idata, qdata=qdata_save, time=time, overwrite=True)

    def publish_batch(
        self, assets: Mapping[str, WaveformSamples]
    ) -> Iterator[ArbPublishStatus]:
        """Publish key/sample pairs in mapping order with no replacement.

        Validate every key and sample set and check for conflicts at call time.
        A conflict or invalid asset raises ArbWaveformError before any asset file
        is written. Iterate the returned iterator to publish and receive each
        confirmed status in order. An I/O error stops iteration and leaves any
        files already installed intact.
        """
        planned: list[tuple[Path, ArbWaveformData | None]] = []
        for key, samples in assets.items():
            path = self.path_for(key)
            planned.append((path, self._prepare_publish(path, samples)))

        def publish_planned() -> Iterator[ArbPublishStatus]:
            for path, data in planned:
                if data is None:
                    yield "existing"
                else:
                    write_npz(path, data, replace=False)
                    yield "created"

        return publish_planned()

    @staticmethod
    def publication_status_at(
        directory: Path, data_key: str, samples: WaveformSamples
    ) -> ArbAssetUpdateStatus:
        """Compare a publication with the asset at directory without writing.

        directory is the asset root, not the entry database root. The comparison
        uses the batch's key and sample validation and exact time/I/Q equality.
        No directory is created. Invalid keys, samples, files and I/O raise.
        """
        path = _asset_path(directory.resolve(), data_key)
        try:
            data = ArbWaveformDatabase._prepare_publish(path, samples)
        except ArbWaveformError as exc:
            if exc.reason != "data_key_exists":
                raise
            return "different"
        return "identical" if data is None else "absent"

    @staticmethod
    def _prepare_publish(
        path: Path, samples: WaveformSamples
    ) -> ArbWaveformData | None:
        data = validate_payload(
            idata=samples.idata, qdata=samples.qdata, time=samples.time, recipe=None
        )
        if path.exists() or path.is_symlink():
            stored = load_npz(path)
            if (
                np.array_equal(stored.time, data.time)
                and np.array_equal(stored.idata, data.idata)
                and np.array_equal(stored.qdata, data.qdata)
            ):
                return None
            raise ArbWaveformError(
                f"Arbitrary waveform {path.stem!r} already exists with different samples",
                reason="data_key_exists",
                data={"data_key": path.stem},
            )
        return data

    def _path_for_write(self, data_key: str, *, overwrite: bool) -> Path:
        """Validate the key and reject early collisions without reserving the path."""
        path = self.path_for(data_key)
        if not overwrite and (path.exists() or path.is_symlink()):
            raise _asset_key_exists(data_key)
        return path

    def import_data(
        self,
        data_key: str,
        *,
        idata: ArrayLike,
        qdata: ArrayLike | None,
        time: ArrayLike,
        overwrite: bool = False,
    ) -> ArbWaveformInfo:
        """Write raw I/Q arrays and return metadata from the saved asset.

        data_key names one asset. Arrays must be finite, one-dimensional and
        equal in length, with 2 to MAX_ARB_WAVEFORM_SAMPLES elements. Time is in
        us, starts at zero and increases strictly. I/Q magnitude cannot exceed
        one; qdata=None supplies zeros. No recipe is stored.
        Unless overwrite=True, a key already occupied or claimed before
        publication raises ArbWaveformError with reason data_key_exists.
        Invalid keys or payloads also raise ArbWaveformError; I/O errors propagate.
        Metadata inspection can fail after the write has completed.
        """
        path = self._path_for_write(data_key, overwrite=overwrite)
        qdata_save = np.zeros_like(idata) if qdata is None else qdata
        data = validate_payload(idata=idata, qdata=qdata_save, time=time, recipe=None)
        _write_asset(path, data, overwrite=overwrite)
        return self.inspect(data_key)

    def import_file(
        self, data_key: str, source_path: str | Path, *, overwrite: bool = False
    ) -> ArbWaveformInfo:
        """Import a waveform file and return metadata from the saved asset.

        data_key starts with an ASCII letter, followed by zero or more ASCII
        letters, digits, or underscores. source_path is a str or Path to an NPZ
        archive with a case-insensitive .npz suffix. This method validates and
        preserves the source samples and optional recipe without re-rendering.

        By default, a key occupied at preflight or publication raises
        ArbWaveformError with reason data_key_exists. Set overwrite=True to
        allow atomically replacing an existing destination. Invalid keys and
        unsupported, unreadable, or invalid sources raise ArbWaveformError.
        Destination write I/O errors propagate. Metadata inspection can fail
        after the write has completed.
        """
        source = Path(source_path)
        if source.suffix.lower() != ".npz":
            raise ArbWaveformError(
                "Only .npz arbitrary waveform imports are supported",
                reason="unsupported_import_format",
                data={"path": str(source)},
            )
        path = self._path_for_write(data_key, overwrite=overwrite)
        data = load_npz(source)
        _write_asset(path, data, overwrite=overwrite)
        return self.inspect(data_key)

    def create_from_formula(
        self,
        data_key: str,
        recipe: FormulaRecipe | dict[str, object],
        *,
        overwrite: bool = False,
    ) -> None:
        """Render and persist a recipe and its arrays; inspect/preview are separate.

        Without overwrite, raise ArbWaveformError with reason data_key_exists
        if the key is already occupied or becomes occupied before publication.
        Recipe validation and other I/O errors propagate.
        """
        path = self._path_for_write(data_key, overwrite=overwrite)
        data = render_formula_recipe(recipe)
        _write_asset(path, data, overwrite=overwrite)

    def update_formula(
        self, data_key: str, recipe: FormulaRecipe | dict[str, object]
    ) -> None:
        """Replace an existing recipe asset without a post-write inspection."""
        path = self.path_for(data_key)
        if not path.exists():
            raise _asset_not_found(data_key, path)
        data = render_formula_recipe(recipe)
        write_npz(path, data)

    def validate_formula(
        self, recipe: FormulaRecipe | dict[str, object]
    ) -> FormulaValidationResult:
        try:
            data = render_formula_recipe(recipe)
        except ArbWaveformError as exc:
            return FormulaValidationResult(
                ok=False,
                reason=exc.reason,
                message=str(exc),
                error_data=exc.data,
            )
        return FormulaValidationResult(ok=True, data=data)

    def delete(self, data_key: str) -> None:
        path = self.path_for(data_key)
        if not path.exists():
            raise _asset_not_found(data_key, path)
        path.unlink()

    def rename(self, old_data_key: str, new_data_key: str) -> None:
        old_path = self.path_for(old_data_key)
        new_path = self.path_for(new_data_key)
        if not old_path.exists():
            raise _asset_not_found(old_data_key, old_path)
        if new_path.exists():
            raise ArbWaveformError(
                f"Arbitrary waveform {new_data_key!r} already exists",
                reason="data_key_exists",
                data={"data_key": new_data_key},
            )
        old_path.rename(new_path)


def _write_asset(path: Path, data: ArbWaveformData, *, overwrite: bool) -> None:
    try:
        write_npz(path, data, replace=overwrite)
    except NpzDestinationExistsError as exc:
        raise _asset_key_exists(path.stem) from exc


def _asset_key_exists(data_key: str) -> ArbWaveformError:
    return ArbWaveformError(
        f"Arbitrary waveform {data_key!r} already exists",
        reason="data_key_exists",
        data={"data_key": data_key},
    )


def _asset_path(directory: Path, data_key: str) -> Path:
    validate_arb_data_key(data_key)
    return directory / f"{data_key}.npz"


def _load_asset(path: Path) -> ArbWaveformData:
    """Read a validated-key asset path, preserving owner missing-key errors."""
    if not path.exists():
        raise _asset_not_found(path.stem, path)
    return load_npz(path)


def _asset_not_found(data_key: str, path: Path) -> ArbWaveformError:
    available = sorted(
        entry.stem
        for entry in path.parent.glob("*.npz")
        if _DATA_KEY_RE.fullmatch(entry.stem)
    )
    return ArbWaveformError(
        f"Arbitrary waveform {data_key!r} not found at {path}. "
        f"Available waveforms: {available}",
        reason="data_key_not_found",
        data={"data_key": data_key, "available": available},
    )


@dataclass(frozen=True)
class _BoundWaveformAssetInfo:
    """Asset owner adapter with an absolute directory, never cached bytes."""

    directory: Path

    def duration(self, data_key: str) -> float:
        """Read current asset duration in microseconds, propagating read errors."""
        return float(self.samples(data_key).time[-1])

    def exists(self, data_key: str) -> bool:
        """Check for a valid key's file without opening it; invalid keys are absent."""
        try:
            path = _asset_path(self.directory, data_key)
        except ArbWaveformError:
            return False
        return path.exists()

    def path_for(self, data_key: str) -> Path:
        """Return the existing asset path in this binding's absolute directory.

        Validate key grammar and file existence without reading its bytes or
        recipe. Raise ArbWaveformError for an invalid/missing key; propagate
        filesystem errors. Other repositories do not affect this path.
        """
        path = _asset_path(self.directory, data_key)
        if not path.exists():
            raise _asset_not_found(data_key, path)
        return path

    def samples(self, data_key: str) -> WaveformSamples:
        """Read validated, isolated arrays from this binding's fixed directory."""
        data = _load_asset(_asset_path(self.directory, data_key))
        return WaveformSamples(
            time=data.time,
            idata=data.idata,
            qdata=data.qdata if data.has_q else None,
        )


def validate_arb_data_key(data_key: object) -> None:
    """Raise ArbWaveformError unless data_key is an ASCII letter followed by letters, digits or underscores.

    This checks key syntax only; it does not access the filesystem.
    """
    if not isinstance(data_key, str) or not _DATA_KEY_RE.fullmatch(data_key):
        raise ArbWaveformError(
            "Arbitrary waveform data key must match "
            r"^[A-Za-z][A-Za-z0-9_]*$",
            reason="invalid_data_key",
            data={"data_key": data_key},
        )


__all__ = [
    "ARB_WAVEFORM_RENDER_SAMPLES_PER_US",
    "MAX_ARB_WAVEFORM_SAMPLES",
    "ArbAssetUpdateStatus",
    "ArbPublishStatus",
    "ArbSampleSummary",
    "ArbWaveformData",
    "ArbWaveformDatabase",
    "ArbWaveformError",
    "ArbWaveformInfo",
    "ArbWaveformListEntry",
    "ArbWaveformPreview",
    "FormulaRecipe",
    "FormulaSegment",
    "FormulaValidationResult",
    "arb_sample_summary",
    "fast_drag_formula_recipe",
    "prepare_preview_series",
    "register_fast_drag_asset",
    "render_formula_recipe",
    "validate_arb_data_key",
    "validate_payload",
]
