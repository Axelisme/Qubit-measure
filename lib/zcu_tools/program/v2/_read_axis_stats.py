"""Named views of accumulated read-axis statistics."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from typing import Literal, Self, overload

import numpy as np
from numpy.typing import NDArray

from zcu_tools.cfg_model import LinearClassifier, ReadoutClassifier

from ._iq_columns import CUBIC_IQ_WIDTH, QUADRATIC_IQ_WIDTH, SECOND, THIRD

type _Sums = NDArray[np.float64]


@dataclass(frozen=True)
class IQ:
    """Unclassified read axis (1, I, Q, I², IQ, Q²), with optional cubics.

    order=2 (default) uses the six components above. order=3 appends
    (I³, I²Q, IQ², Q³). Other orders raise ValueError.

    read names one logical compiled readout, present once on each Branch path.
    tone is None for PulseReadout or a zero-based MuxReadout cfg tone position.
    None also selects a mux's only tone; multi-tone mux requires an explicit
    position and lists available tones on error. By default values use normalized
    ADC coordinates without IQ-offset subtraction. offset_corrected=True
    subtracts the native QICK offset from I and Q before forming moments.
    shot_sums accepts that opt-in only for one quadratic axis on a single ADC
    with one integrated read per shot and no registered shot masks.
    The integer constants name the feature columns in order.
    """

    # Keep column indices as ints, including the conventional spelling IQ.I.
    from ._iq_columns import I2_COLUMN as I2
    from ._iq_columns import I2Q_COLUMN as I2Q
    from ._iq_columns import I3_COLUMN as I3
    from ._iq_columns import I_COLUMN as I
    from ._iq_columns import IQ2_COLUMN as IQ2
    from ._iq_columns import IQ_COLUMN as IQ
    from ._iq_columns import ONE_COLUMN as ONE
    from ._iq_columns import Q2_COLUMN as Q2
    from ._iq_columns import Q3_COLUMN as Q3
    from ._iq_columns import Q_COLUMN as Q

    read: str
    tone: int | None = None
    order: Literal[2, 3] = 2
    offset_corrected: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if self.order not in (2, 3):
            raise ValueError(f"IQ order must be 2 or 3, got {self.order!r}")

    @overload
    def __get__(self, obj: None, owner: type) -> IQ: ...

    @overload
    def __get__(self, obj: ProductSums, owner: type) -> IQStats: ...

    @overload
    def __get__(self, obj: object, owner: type) -> IQ | IQStats: ...

    def __get__(self, obj: object, owner: type) -> IQ | IQStats:
        return _iq_view(obj, self) if isinstance(obj, ProductSums) else self


@dataclass(frozen=True)
class Classify:
    """A one-hot classified read axis, in g/e/other, g/e, or g/e/f order.

    read names one logical compiled readout, present once on each Branch path.
    tone is None for PulseReadout or a zero-based MuxReadout cfg tone position.
    None also selects a mux's only tone; multi-tone mux requires an explicit
    position and lists available tones on error.
    classifier overrides that read's calibration; None selects its cfg calibration.
    Missing calibration and circle radius raise ValueError at shot_sums construction.
    Calibration is detached. In a ProductSums declaration this axis asserts
    that the stored class order is g, then e; other orders are unsupported.
    """

    read: str
    tone: int | None = None
    classifier: ReadoutClassifier | None = None

    @overload
    def __get__(self, obj: None, owner: type) -> Classify: ...

    @overload
    def __get__(self, obj: ProductSums, owner: type) -> _ClassStats: ...

    @overload
    def __get__(self, obj: object, owner: type) -> Classify | _ClassStats: ...

    def __get__(self, obj: object, owner: type) -> Classify | _ClassStats:
        return _classified_view(obj, self) if isinstance(obj, ProductSums) else self


type _Axis = Classify | IQ


class IQStats:
    """Read float64 totals for one IQ axis, keeping all leading dimensions.

    Pass sums ending in six (order 2) or ten (order 3) columns in IQ's order.
    Invalid dtype or width raises ValueError. Raw totals borrow the data.
    Mean and uncentered moments divide by count, giving NaN where count is
    zero or missing. Third-order properties raise ValueError on order 2.
    """

    def __init__(self, data: _Sums, *, _axes: tuple[_Axis, ...] = ()) -> None:
        _check_dtype(data)
        if data.ndim < 1 or data.shape[-1] not in (QUADRATIC_IQ_WIDTH, CUBIC_IQ_WIDTH):
            raise ValueError(
                f"IQStats expected final axis length 6 or 10, got {data.shape}"
            )
        self._sums = data
        self._axes = _axes

    def __getitem__(self, selection: _ClassSelection) -> IQStats:
        """Select a class such as s.herald.g and drop its axis.

        Raise ValueError if the classification axis is absent, including for
        an IQStats constructed directly from an array.
        """
        data, axes = _select_class(self._sums, self._axes, selection)
        return IQStats(data, _axes=axes)

    @property
    def sums(self) -> _Sums:
        """Original totals, including the final IQ feature axis."""
        return self._sums

    @property
    def shape(self) -> tuple[int, ...]:
        """All dimensions except the IQ feature axis."""
        return self._sums.shape[:-1]

    @property
    def order(self) -> Literal[2, 3]:
        """Highest moment order: 2 for six columns or 3 for ten."""
        return 2 if self._sums.shape[-1] == QUADRATIC_IQ_WIDTH else 3

    @property
    def count(self) -> _Sums:
        """Acquired shot count, zero for empty classes or NaN for missing cells."""
        return self._sums[..., IQ.ONE]

    @property
    def sum_i(self) -> _Sums:
        """Sum of I."""
        return self._sums[..., IQ.I]

    @property
    def sum_q(self) -> _Sums:
        """Sum of Q."""
        return self._sums[..., IQ.Q]

    @property
    def sum_i2(self) -> _Sums:
        """Sum of I squared."""
        return self._sums[..., IQ.I2]

    @property
    def sum_iq(self) -> _Sums:
        """Sum of same-shot I times Q."""
        return self._sums[..., IQ.IQ]

    @property
    def sum_q2(self) -> _Sums:
        """Sum of Q squared."""
        return self._sums[..., IQ.Q2]

    @property
    def sum_i3(self) -> _Sums:
        """Sum of I cubed."""
        self._require_cubic()
        return self._sums[..., IQ.I3]

    @property
    def sum_i2q(self) -> _Sums:
        """Sum of same-shot I squared times Q."""
        self._require_cubic()
        return self._sums[..., IQ.I2Q]

    @property
    def sum_iq2(self) -> _Sums:
        """Sum of same-shot I times Q squared."""
        self._require_cubic()
        return self._sums[..., IQ.IQ2]

    @property
    def sum_q3(self) -> _Sums:
        """Sum of Q cubed."""
        self._require_cubic()
        return self._sums[..., IQ.Q3]

    @property
    def mean(self) -> NDArray[np.complex128]:
        """Complex average with I as the real part and Q as the imaginary part."""
        first = self.moment1
        mean = np.empty(self.shape, dtype=np.complex128)
        mean.real = first[..., 0]
        mean.imag = first[..., 1]
        return mean

    @property
    def moment1(self) -> _Sums:
        """Mean I and Q, shape (*shape, 2)."""
        return self._normalize(self._sums[..., IQ.I : IQ.Q + 1], 1)

    @property
    def moment2(self) -> _Sums:
        """Uncentered second moments, shape (*shape, 2, 2) in I/Q order."""
        return self._normalize(self._sums[..., SECOND], 2)

    @property
    def moment3(self) -> _Sums:
        """Uncentered third moments, shape (*shape, 2, 2, 2) in I/Q order."""
        self._require_cubic()
        return self._normalize(self._sums[..., THIRD], 3)

    def _require_cubic(self) -> None:
        if self.order != 3:
            raise ValueError("third-order IQ statistics require ten columns")

    def _normalize(self, values: _Sums, order: int) -> _Sums:
        count = self.count
        denominator = np.where(count > 0, count, np.nan)
        return values / denominator.reshape(*self.shape, *((1,) * order))


@dataclass(frozen=True)
class _ClassSelection:
    """A g/e coordinate and its counts, preserving other classification axes."""

    axis: object
    index: int
    count: _Sums


@dataclass(frozen=True)
class _ClassStats:
    """Class totals with all IQ axes fixed at their constant component."""

    _axis: object
    _counts: _Sums
    _position: int

    @property
    def g(self) -> _ClassSelection:
        """Select ground shots and expose their per-cell count."""
        return self._selection(0)

    @property
    def e(self) -> _ClassSelection:
        """Select excited shots and expose their per-cell count."""
        return self._selection(1)

    def _selection(self, index: int) -> _ClassSelection:
        count = _slice_class(self._counts, self._position, index)
        return _ClassSelection(self._axis, index, count)


class ProductSums:
    """Read a float64 joint array using a subclass's declared Classify and IQ axes.

    Declare axes as named class attributes, e.g. iq = IQ("readout"). Pass
    the resulting class's axes to product_sums. Wrap its output or loaded sums
    with the same class. The trailing dimensions must match the declared order
    and widths; preceding dimensions are scan or batch axes. An instance's
    axes describe its current view, excluding selected classes. A Classify
    declaration requires known g/e order; an explicit non-linear classifier
    or a width other than two is rejected with ValueError. Wrapping an array
    cannot verify its readout labels, class order or calibration provenance.
    """

    # The class declares the acquire layout; each view carries its remaining axes.
    axes: tuple[_Axis, ...] = ()

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        # Read descriptors without binding them, in class declaration order.
        declarations: dict[str, object] = {}
        for base in reversed(cls.__mro__):
            declarations.update(vars(base))
        cls.axes = tuple(
            axis for axis in declarations.values() if isinstance(axis, (Classify, IQ))
        )
        if len({id(axis) for axis in cls.axes}) != len(cls.axes):
            raise ValueError(
                "declare each read axis with its own IQ or Classify object"
            )

    def __init__(self, data: _Sums) -> None:
        _check_dtype(data)
        widths = tuple(_declared_width(axis) for axis in self.axes)
        if not widths:
            raise ValueError(
                "declare at least one IQ or Classify axis on a ProductSums subclass"
            )
        if data.shape[-len(widths) :] != widths:
            raise ValueError(
                f"declared feature shape {widths} (Classify requires g/e); got {data.shape}"
            )
        self._sums = data

    @property
    def sums(self) -> _Sums:
        """Borrowed joint totals in declaration order, with selected axes removed."""
        return self._sums

    @property
    def shape(self) -> tuple[int, ...]:
        """Scan and batch dimensions, followed by unselected classification widths."""
        axes = self.axes
        scan_ndim = self._sums.ndim - len(axes)
        return self._sums.shape[:scan_ndim] + tuple(
            width
            for axis, width in zip(axes, self._sums.shape[scan_ndim:], strict=True)
            if isinstance(axis, Classify)
        )

    def __getitem__(self, selection: _ClassSelection) -> Self:
        """Select a class such as s.herald.g and drop its axis from the totals.

        Raise ValueError if the classification axis is absent or already selected.
        """
        data, axes = _select_class(self._sums, self.axes, selection)
        view = copy(self)
        view._sums = data
        view.axes = axes
        return view


def _iq_view(source: ProductSums, iq: IQ) -> IQStats:
    data, axes = _project(source, iq)
    index = next(index for index, axis in enumerate(axes) if axis is iq)
    # A projected IQStats always has its IQ column axis last.
    data = np.moveaxis(data, index - len(axes), -1)
    return IQStats(data, _axes=(*axes[:index], *axes[index + 1 :], iq))


def _classified_view(source: ProductSums, axis: Classify) -> _ClassStats:
    data, axes = _project(source)
    position = _class_axis_index(axes, axis) - len(axes)
    return _ClassStats(axis, data, position)


def _project(
    source: ProductSums, iq: IQ | None = None
) -> tuple[_Sums, tuple[_Axis, ...]]:
    # Other IQ axes contribute the per-shot constant, not a sum over moments.
    axes = source.axes
    keep = [isinstance(axis, Classify) or axis is iq for axis in axes]
    indices = [slice(None) if retain else IQ.ONE for retain in keep]
    return source.sums[..., *indices], tuple(
        axis for axis, retain in zip(axes, keep, strict=True) if retain
    )


def _declared_width(axis: _Axis) -> int:
    if isinstance(axis, IQ):
        return QUADRATIC_IQ_WIDTH if axis.order == 2 else CUBIC_IQ_WIDTH
    if axis.classifier is not None and not isinstance(
        axis.classifier, LinearClassifier
    ):
        raise ValueError(
            f"{axis.read!r}: named classification requires known g/e order"
        )
    return 2


def _class_axis_index(axes: tuple[_Axis, ...], selected: object) -> int:
    for index, axis in enumerate(axes):
        if axis is selected:
            return index
    raise ValueError("classification axis is absent or already selected")


def _slice_class(data: _Sums, position: int, index: int) -> _Sums:
    return data[..., index, *((slice(None),) * (-position - 1))]


def _select_class(
    data: _Sums, axes: tuple[_Axis, ...], selection: _ClassSelection
) -> tuple[_Sums, tuple[_Axis, ...]]:
    index = _class_axis_index(axes, selection.axis)
    return (
        _slice_class(data, index - len(axes), selection.index),
        axes[:index] + axes[index + 1 :],
    )


def _check_dtype(data: object) -> None:
    if not isinstance(data, np.ndarray) or data.dtype != np.float64:
        raise ValueError("shot sums must be a float64 ndarray")
