"""FTF preparation keys and bounded envelope fingerprints."""

from collections import OrderedDict
from dataclasses import fields, is_dataclass
from fractions import Fraction
from hashlib import sha256
from sys import getsizeof

import numpy as np

from zcu_tools.simulate.boundary import AcquireRequest, PulseEnvelope
from zcu_tools.simulators.ftf.environment.readout import FTFReadoutConfig
from zcu_tools.simulators.preparation_cache import owned_bytes

_ENVELOPE_FIELDS = fields(PulseEnvelope)
_BUILTIN_ENVELOPE_LAYOUT = tuple(field.name for field in _ENVELOPE_FIELDS) == (
    "sample_period_ticks",
    "values",
)
_ENVELOPE_FIELD_BYTES = sum(getsizeof(field.name) for field in _ENVELOPE_FIELDS)
_COMPLEX_BYTES = getsizeof(0j)


class EnvelopeEncoder:
    """Source-scoped byte-bounded LRU of immutable envelope SHA256 fingerprints.

    encode accepts core-owned immutable PulseEnvelope tuples, retaining a strong
    reference so object identities cannot be recycled while resident. No request
    or borrowed ndarray is retained. max_bytes is adjustable between serialized
    calls; zero disables residency. resident_bytes includes full envelope tuples,
    numeric objects, fingerprint bytes, entry metadata and the Python LRU container.
    Shared objects across entries are conservatively charged again. Exact builtin
    PulseEnvelope records with integer periods and builtin complex tuples use
    arithmetic charges per scalar and tuple occurrence, including shared scalars
    and empty tuples.
    This can overestimate ownership and evict earlier, but never underestimates
    the generic object walk. Other layouts/types retain generic accounting.
    builds/hits count full-content hashes/reuses cumulatively, even across clear().
    """

    def __init__(self, max_bytes: int = 32 * 1024**2) -> None:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("envelope max_bytes must be a nonnegative integer")
        self.max_bytes = max_bytes
        self.builds = 0
        self.hits = 0
        self.resident_bytes = 0
        self._entries: OrderedDict[int, tuple[PulseEnvelope, bytes, int]] = (
            OrderedDict()
        )
        self._entry_bytes = 0

    def clear(self) -> None:
        """Release every fingerprint and envelope, preserving cumulative counters."""
        self._entries.clear()
        self._entry_bytes = 0
        self.resident_bytes = 0

    def encode(self, envelope: PulseEnvelope) -> bytes:
        """Return a content-only 32-byte fingerprint of one immutable envelope.

        SHA256 covers a domain separator and the complete binary stream: envelope
        type, ndarray types, dtypes, shapes, sample times and complex values.
        Object identity only selects resident reuse; it never enters the digest.
        A miss (including disabled residency) serializes and hashes all samples.
        """
        if self.resident_bytes > self.max_bytes:
            self._trim()
        identity = id(envelope)
        entry = self._entries.get(identity)
        if entry is not None:
            self._entries.move_to_end(identity)
            self.hits += 1
            return entry[1]
        self.builds += 1
        payload = bytearray()

        def frame(data: bytes) -> None:
            payload.extend(len(data).to_bytes(8, "little"))
            payload.extend(data)

        frame(type(envelope).__qualname__.encode())
        for values, dtype in (
            (envelope.sample_period_ticks, np.int64),
            (envelope.values, np.complex128),
        ):
            array = np.asarray(values, dtype=dtype)
            frame(type(array).__qualname__.encode())
            frame(array.dtype.str.encode())
            frame(repr(array.shape).encode())
            frame(array.tobytes())
        digest = sha256(b"PulseEnvelopeContent-v1")
        digest.update(payload)
        encoded = digest.digest()
        if self.max_bytes == 0:
            return encoded
        size = (
            _envelope_bytes(envelope)
            + getsizeof(encoded)
            + getsizeof(identity)
            + getsizeof((envelope, encoded, 0))
            + getsizeof(0)
        )
        if size <= self.max_bytes:
            self._entries[identity] = (envelope, encoded, size)
            self._entry_bytes += size
            self._trim()
        return encoded

    def _trim(self) -> None:
        self.resident_bytes = getsizeof(self._entries) + self._entry_bytes
        while self._entries and self.resident_bytes > self.max_bytes:
            _, entry = self._entries.popitem(last=False)
            self._entry_bytes -= entry[2]
            self.resident_bytes = getsizeof(self._entries) + self._entry_bytes
        if not self._entries:
            self.clear()


def preparation_key(
    request: AcquireRequest,
    readout: FTFReadoutConfig,
    *,
    encoder: EnvelopeEncoder | None = None,
) -> bytes:
    """Hash all detached C1/layout/readout values, excluding sampling identities.

    Physical/numeric generation and engine lifetime are managed by the owner,
    which clears the cache before lookup on any generation change. Borrowed C1
    arrays are read on every lookup; no program or array identity is trusted.
    Numeric envelopes use bulk binary encoding rather than per-sample recursion.
    Optional source-owned encoder reuses only immutable envelope fingerprints;
    omitting it computes the same digest without retaining any envelopes. Each
    outer occurrence hashes only a domain tag and the 32-byte fingerprint. These
    keys serve only process-local preparation reuse.
    """
    digest = sha256()
    envelope_encoder = EnvelopeEncoder(0) if encoder is None else encoder

    def frame(data: bytes) -> None:
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)

    def visit(value: object) -> None:
        if isinstance(value, PulseEnvelope):
            frame(b"PulseEnvelopeFingerprint-v1")
            frame(envelope_encoder.encode(value))
            return
        frame(type(value).__qualname__.encode())
        if isinstance(value, np.ndarray):
            frame(value.dtype.str.encode())
            frame(repr(value.shape).encode())
            frame(value.tobytes())
        elif is_dataclass(value) and not isinstance(value, type):
            for field in fields(value):
                frame(field.name.encode())
                visit(getattr(value, field.name))
        elif isinstance(value, tuple):
            frame(str(len(value)).encode())
            for child in value:
                visit(child)
        elif value is None or isinstance(
            value, (str, int, float, complex, bool, Fraction)
        ):
            frame(repr(value).encode())
        else:
            raise ValueError(f"unsupported preparation content: {type(value).__name__}")

    for field in fields(request):
        if field.name not in ("root_seed", "sequence", "rng_version"):
            frame(field.name.encode())
            visit(getattr(request, field.name))
    visit(readout)
    return digest.digest()


def _envelope_bytes(envelope: PulseEnvelope) -> int:
    """Charge admitted builtin tuples arithmetically, otherwise walk ownership."""
    if (
        not _BUILTIN_ENVELOPE_LAYOUT
        or type(envelope) is not PulseEnvelope
        or type(envelope.values) is not tuple
        or not all(type(value) is complex for value in envelope.values)
    ):
        return owned_bytes(envelope)
    # Tuple sizes include item pointers. Repeated scalar identities and a shared
    # empty tuple are charged per occurrence rather than deduplicated, so this
    # remains an upper bound without a recursive walk or per-scalar getsizeof.
    return (
        getsizeof(envelope)
        + (getsizeof(vars(envelope)) if hasattr(envelope, "__dict__") else 0)
        + _ENVELOPE_FIELD_BYTES
        + getsizeof(envelope.sample_period_ticks)
        + getsizeof(envelope.values)
        + len(envelope.values) * _COMPLEX_BYTES
    )
