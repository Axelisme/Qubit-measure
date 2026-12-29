from dataclasses import dataclass, replace
from typing import Annotated

import numpy as np
import pytest
import zcu_tools.experiment as experiment
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from zcu_tools.datafile import DataArray


def test_unit_conversion_preserves_representable_values_or_rejects_loss() -> None:
    @dataclass
    class Sweep(experiment.BaseResult):
        frequency: Annotated[
            NDArray[np.float16], experiment.DataMeta("Frequency", unit="MHz")
        ]

    with pytest.raises(ValueError, match="Frequency.*representable"):
        Sweep(np.array([1.0], dtype=np.float16)).save()
    with pytest.raises(ValueError, match="Frequency.*representable"):
        Sweep.load(
            {"Frequency": DataArray(np.array([0.001], dtype=np.float16), unit="Hz")}
        )

    # A million does not fit in float16, but these scaled coordinates do.
    original = Sweep(np.array([0, 0.03125, np.nan], dtype=np.float16))
    data = original.save()
    assert data["Frequency"].values.dtype == np.float16
    np.testing.assert_array_equal(Sweep.load(data).frequency, original.frequency)


def test_result_uses_storage_units_and_reconstructs_memory_types() -> None:
    @dataclass
    class Result(experiment.BaseResult):
        frequencies: Annotated[
            NDArray[np.float32], experiment.DataMeta("Frequency", unit="MHz")
        ]
        detune: Annotated[float | None, experiment.DataMeta("Detune", unit="MHz")]
        time: Annotated[
            float, experiment.DataMeta("Time", unit="us", storage_unit="us")
        ]
        labels: Annotated[tuple[str, ...], experiment.DataMeta("Labels")]
        samples: Annotated[list[int], experiment.DataMeta("Samples")]
        missing: Annotated[float | None, experiment.DataMeta("Missing")] = 7.0

    result = Result(
        np.array([1.25, np.nan], dtype=np.float32), 0.0, 2.0, ("e", "g"), [], None
    )
    arrays = result.save()
    assert arrays["Frequency"].unit == "Hz"
    assert arrays["Frequency"].values.dtype == np.float32
    assert_allclose(arrays["Frequency"].values.astype(np.float32), [1250000.0, np.nan])
    assert arrays["Detune"].dims == ()
    assert arrays["Detune"].values.shape == ()
    assert arrays["Detune"].values.item() == 0.0
    assert arrays["Time"].dims == ()
    assert arrays["Time"].unit == "us"
    assert arrays["Labels"].dims == ("Labels",)
    assert arrays["Samples"].dims == ("Samples",)
    assert arrays["Samples"].values.dtype == np.int64
    assert "Missing" not in arrays
    restored = Result.load(arrays)
    assert_allclose(restored.frequencies, result.frequencies)
    assert type(restored.detune) is float
    assert restored.labels == ("e", "g")
    assert restored.samples == []
    assert restored.missing is None


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("Time", DataArray([1e-6, 2e-6], unit="us")),
        ("Time", DataArray(np.array([1e-6, 2e-6], dtype=np.float32), unit="s")),
        ("Signal", DataArray(np.zeros((2, 2)), dims=("Channel", "Time"))),
        ("Signal", DataArray(np.zeros((3, 2)), dims=("Time", "Channel"))),
    ],
)
def test_direct_load_rejects_incompatible_arrays(key: str, bad: DataArray) -> None:
    @dataclass
    class Result(experiment.BaseResult):
        times: Annotated[NDArray[np.float64], experiment.DataMeta("Time", unit="us")]
        signal: Annotated[
            NDArray[np.float64], experiment.DataMeta("Signal", dims=("Time", "Channel"))
        ]

    arrays = Result(np.array([1.0, 2.0]), np.zeros((2, 2))).save()
    with pytest.raises(ValueError, match=f"/vars/{key}"):
        Result.load({**arrays, key: bad})
    del arrays["Signal"]
    with pytest.raises(ValueError, match="/vars/Signal"):
        Result.load(arrays)


def test_numpy_byte_strings_use_utf8_storage_and_restore_the_declared_dtype() -> None:
    @dataclass
    class Result(experiment.BaseResult):
        labels: Annotated[NDArray[np.bytes_], experiment.DataMeta("Labels")]

    label = "IQ²".encode()
    arrays = Result(np.array([label], dtype=np.bytes_)).save()
    assert arrays["Labels"].values.tolist() == ["IQ²"]
    restored = Result.load(arrays)
    assert restored.labels.dtype.kind == "S"
    assert restored.labels.tolist() == [label]


@dataclass
class Bounds(experiment.BaseResult):
    lower: Annotated[float | None, experiment.DataMeta("Lower", unit="MHz")]
    upper: Annotated[float | None, experiment.DataMeta("Upper", unit="MHz")]

    def validate(self) -> None:
        if (self.lower is None) != (self.upper is None):
            raise ValueError("Bounds must be supplied together")


def test_save_rejects_incomplete_bounds_without_restricting_construction() -> None:
    pending = Bounds(1.0, None)
    with pytest.raises(ValueError, match="Bounds must be supplied together"):
        pending.save()


def test_load_validates_the_restored_result_with_optional_fields() -> None:
    complete = Bounds(1.0, 2.0)
    data = complete.save()
    assert Bounds.load(data) == complete
    assert Bounds.load({}) == Bounds(None, None)
    del data["Lower"]
    with pytest.raises(ValueError, match="Bounds must be supplied together"):
        Bounds.load(data)


def test_direct_save_and_load_agree_on_shared_named_lengths() -> None:
    @dataclass
    class Result(experiment.BaseResult):
        times: Annotated[NDArray[np.float64], experiment.DataMeta("Time")]
        signal: Annotated[
            NDArray[np.float64], experiment.DataMeta("Signal", dims=("Time",))
        ]

    result = Result(np.array([1.0, 2.0]), np.zeros(2))
    with pytest.raises(ValueError, match="dimension 'Time'"):
        replace(result, signal=np.zeros(3)).save()
    arrays = result.save()
    arrays["Time"] = DataArray(
        [1.0, 2.0]
    )  # Omitted dims resolve to the key in memory too.
    assert_allclose(Result.load(arrays).times, result.times)
