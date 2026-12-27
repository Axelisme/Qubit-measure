"""Named views of accumulated read-axis statistics."""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, field
from typing import Literal, Self, overload

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.cfg_model import ReadoutClassifier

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
    Calibration is detached. In a ProductSums subclass the declaration says only
    which read to look at; the classes come with the data.
    """

    read: str
    tone: int | None = None
    classifier: ReadoutClassifier | None = None

    @overload
    def __get__(self, obj: None, owner: type) -> Classify: ...

    @overload
    def __get__(self, obj: ProductSums, owner: type) -> ClassifiedReadout: ...

    @overload
    def __get__(self, obj: object, owner: type) -> Classify | ClassifiedReadout: ...

    def __get__(self, obj: object, owner: type) -> Classify | ClassifiedReadout:
        return _classified_view(obj, self) if isinstance(obj, ProductSums) else self


type _Axis = Classify | IQ
# A declared axis with the classes found in the data, or None for an IQ axis.
type _ViewAxis = tuple[_Axis, ReadoutClasses | None]


class IQStats:
    """Read float64 totals for one IQ axis, keeping all leading dimensions.

    Pass sums ending in six (order 2) or ten (order 3) columns in IQ's order.
    Invalid dtype or width raises ValueError. Raw totals borrow the data.
    Mean and uncentered moments divide by count, giving NaN where count is
    zero or missing. Third-order properties raise ValueError on order 2.
    """

    def __init__(self, data: _Sums, *, _axes: tuple[_ViewAxis, ...] = ()) -> None:
        _check_dtype(data)
        if data.ndim < 1 or data.shape[-1] not in (QUADRATIC_IQ_WIDTH, CUBIC_IQ_WIDTH):
            raise ValueError(
                f"IQStats expected final axis length 6 or 10, got {data.shape}"
            )
        self._sums = data
        self._axes = _axes

    def __getitem__(
        self, selection: ClassSelection | tuple[ClassSelection, ...]
    ) -> IQStats:
        """Select a class such as s.herald.g, or several, and drop their axes.

        Raise ValueError if a classification axis is absent, including for
        an IQStats constructed directly from an array.
        """
        data, axes = _select_classes(self._sums, self._axes, selection)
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
class ClassSelection:
    """One class of a classified readout, and its counts in the data it came from.

    Use it as a condition, for example s[s.q1.e]. count keeps the scan axes and
    every other classification axis. source is the data it was read from and axis
    the declared Classify object.
    """

    source: ProductSums
    axis: object
    label: str
    count: _Sums


@dataclass(frozen=True)
class ClassifiedReadout:
    """The classes of one readout, each read as an attribute such as state.e.

    source is the data it was read from and axis the declared Classify object.
    """

    source: ProductSums
    axis: object
    _read: str
    _classes: ReadoutClasses
    _counts: _Sums
    _position: int

    @property
    def labels(self) -> tuple[str, ...]:
        """Class names in column order, for example ("g", "e", "other")."""
        return self._classes.labels

    @property
    def g(self) -> ClassSelection:
        """Select ground shots and expose their per-cell count."""
        return self._selection("g")

    @property
    def e(self) -> ClassSelection:
        """Select excited shots and expose their per-cell count."""
        return self._selection("e")

    # The remaining classes depend on the calibration of each run.
    def __getattr__(self, label: str) -> ClassSelection:
        """Select any other class, such as other or f; ValueError lists the classes."""
        if label.startswith("_"):
            raise AttributeError(label)
        return self._selection(label)

    def _selection(self, label: str) -> ClassSelection:
        index = _class_column(self._read, self._classes, label)
        count = _slice_class(self._counts, self._position, index)
        return ClassSelection(self.source, self.axis, label, count)


class ProductSums:
    """What one run measured: joint shot sums over a subclass's declared axes.

    Declare axes as named class attributes, e.g. iq = IQ("readout"). Pass
    the resulting class's axes to product_sums. Wrap its output or loaded sums
    with the same class. The trailing dimensions must match the declared order
    and widths; preceding dimensions are scan or batch axes.

    classes describes each Classify axis in declared order, from the reducer's
    classes or the loaded file; it is required exactly when there are any. The
    object holds the measured sums and never corrects them for misreads.
    A wrong dtype, width or number of classes raises ValueError. Wrapping an
    array cannot verify that its readouts or calibration are the declared ones.

    An instance's axes and classes describe its current view, excluding
    selected classes.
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

    def __init__(self, data: _Sums, *, classes: Sequence[ReadoutClasses] = ()) -> None:
        _check_dtype(data)
        if not self.axes:
            raise ValueError(
                "declare at least one IQ or Classify axis on a ProductSums subclass"
            )
        classified = sum(isinstance(axis, Classify) for axis in self.axes)
        if len(classes) != classified:
            raise ValueError(
                f"{type(self).__name__} declares {classified} classified readout(s), "
                f"got classes for {len(classes)}"
            )
        widths = tuple(_width(axis) for axis in _view_axes(self.axes, classes))
        if data.shape[-len(widths) :] != widths:
            raise ValueError(f"declared feature shape {widths}, got {data.shape}")
        self._sums = data
        self._classes = tuple(classes)

    @property
    def sums(self) -> _Sums:
        """Borrowed joint totals in declaration order, with selected axes removed."""
        return self._sums

    @property
    def classes(self) -> tuple[ReadoutClasses, ...]:
        """The classes of each unselected classified readout, in declared order."""
        return self._classes

    @property
    def count(self) -> _Sums:
        """Number of shots in this view, keeping unselected classification axes."""
        return _project(self)[0]

    @property
    def shape(self) -> tuple[int, ...]:
        """Scan and batch dimensions, followed by unselected classification widths."""
        scan_ndim = self._sums.ndim - len(self.axes)
        return self._sums.shape[:scan_ndim] + tuple(
            len(item.labels) for item in self.classes
        )

    def __getitem__(
        self, selection: ClassSelection | tuple[ClassSelection, ...]
    ) -> Self:
        """Select classes such as s.q1.e, or s.q1.e, s.q2.g, and drop their axes.

        Conditions on several readouts must all hold; their order does not matter.
        Raise ValueError if a classification axis is absent or already selected.
        """
        data, axes = _select_classes(
            self._sums, _view_axes(self.axes, self._classes), selection
        )
        view = copy(self)
        view._sums = data
        view.axes = tuple(declared for declared, _ in axes)
        view._classes = tuple(classes for _, classes in axes if classes is not None)
        return view


def _view_axes(
    axes: tuple[_Axis, ...], classes: Sequence[ReadoutClasses]
) -> tuple[_ViewAxis, ...]:
    remaining = iter(classes)
    return tuple(
        (axis, next(remaining) if isinstance(axis, Classify) else None) for axis in axes
    )


def _iq_view(source: ProductSums, iq: IQ) -> IQStats:
    data, axes = _project(source, iq)
    index = _axis_index(axes, iq)
    # A projected IQStats always has its IQ column axis last.
    data = np.moveaxis(data, index - len(axes), -1)
    return IQStats(data, _axes=(*axes[:index], *axes[index + 1 :], axes[index]))


def _classified_view(source: ProductSums, axis: Classify) -> ClassifiedReadout:
    data, axes = _project(source)
    index = _axis_index(axes, axis)
    classes = axes[index][1]
    assert classes is not None  # __init__ gives every Classify axis its classes.
    return ClassifiedReadout(source, axis, axis.read, classes, data, index - len(axes))


def _project(
    source: ProductSums, iq: IQ | None = None
) -> tuple[_Sums, tuple[_ViewAxis, ...]]:
    # Other IQ axes contribute the per-shot constant, not a sum over moments.
    axes = _view_axes(source.axes, source.classes)
    keep = [classes is not None or declared is iq for declared, classes in axes]
    indices = [slice(None) if retain else IQ.ONE for retain in keep]
    return source.sums[..., *indices], tuple(
        axis for axis, retain in zip(axes, keep, strict=True) if retain
    )


def _width(axis: _ViewAxis) -> int:
    declared, classes = axis
    if classes is not None:
        return len(classes.labels)
    assert isinstance(declared, IQ)  # Only an IQ axis has no classes.
    return QUADRATIC_IQ_WIDTH if declared.order == 2 else CUBIC_IQ_WIDTH


def _axis_index(axes: tuple[_ViewAxis, ...], selected: object) -> int:
    for index, (declared, _) in enumerate(axes):
        if declared is selected:
            return index
    raise ValueError("classification axis is absent or already selected")


def _class_column(read: str, classes: ReadoutClasses, label: str) -> int:
    if label not in classes.labels:
        raise ValueError(
            f"readout {read!r} has no class {label!r}; "
            f"its classes are {', '.join(classes.labels)}"
        )
    return classes.labels.index(label)


def _slice_class(data: _Sums, position: int, index: int) -> _Sums:
    return data[..., index, *((slice(None),) * (-position - 1))]


def _select_classes(
    data: _Sums,
    axes: tuple[_ViewAxis, ...],
    selection: ClassSelection | tuple[ClassSelection, ...],
) -> tuple[_Sums, tuple[_ViewAxis, ...]]:
    for one in selection if isinstance(selection, tuple) else (selection,):
        index = _axis_index(axes, one.axis)
        declared, classes = axes[index]
        assert classes is not None  # A selection always names a Classify axis.
        # Look the name up in this data, which may order its classes differently.
        column = _class_column(declared.read, classes, one.label)
        data = _slice_class(data, index - len(axes), column)
        axes = axes[:index] + axes[index + 1 :]
    return data, axes


def _check_dtype(data: object) -> None:
    if not isinstance(data, np.ndarray) or data.dtype != np.float64:
        raise ValueError("shot sums must be a float64 ndarray")
