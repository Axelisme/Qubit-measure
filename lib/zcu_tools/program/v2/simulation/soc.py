"""QICK transport adapter requiring an explicitly assembled simulation binding."""

from collections.abc import Sequence
from math import prod

import numpy as np
from numpy.typing import NDArray
from qick import QickConfig

from zcu_tools.simulate.boundary import (
    AcquireRequest,
    CancellationQuery,
    Cancelled,
    RoundSignals,
)

from .binding import SimulationBinding
from .result import IntegratedRound
from .signals import StatisticsCopier, pack_signals


def _validate_routes(routes: object) -> None:
    if not isinstance(routes, tuple) or any(
        not isinstance(route, tuple)
        or len(route) != 2
        or any(not isinstance(channel, int) for channel in route)
        for route in routes
    ):
        raise TypeError("routes must be a tuple of (int, int) generator/ADC pairs")


def _validate_drive_generators(drive_generators: object) -> None:
    if not isinstance(drive_generators, tuple) or any(
        not isinstance(gen, int) for gen in drive_generators
    ):
        raise TypeError("drive_generators must be a tuple of integer channels")


class SimulationSoc(QickConfig):
    """Bound offline SoC; no implicit noise mode and no driver ownership.

    routes is a tuple of (generator, ADC) integer pairs. drive_generators is a
    tuple of additional generator indices that can emit pulses without an ADC
    connection. It does not add any ADC routes. Other containers, malformed
    pairs and non-integer channels raise TypeError at construction. Channels
    outside the caller's compile profile raise ValueError. Using an unbound
    generator or ADC route fails before numeric execution.
    Getters retain the last completed realization, never execute or resample it.
    """

    # Consumers forward this board-owned identity without importing simulation.
    is_mock: bool = True

    def __init__(
        self,
        soccfg: QickConfig,
        binding: SimulationBinding,
        *,
        routes: tuple[tuple[int, int], ...],
        drive_generators: tuple[int, ...] = (),
    ) -> None:
        _validate_routes(routes)
        _validate_drive_generators(drive_generators)
        super().__init__(soccfg.get_cfg())
        self.binding = binding
        self.routes = routes
        self._drive_generators = drive_generators
        for gen, adc in routes:
            if not 0 <= gen < len(self["gens"]) or not 0 <= adc < len(self["readouts"]):
                raise ValueError(f"invalid simulation route {(gen, adc)}")
        for gen in drive_generators:
            if not 0 <= gen < len(self["gens"]):
                raise ValueError(f"invalid simulation drive generator {gen}")
        self._request: AcquireRequest | None = None
        self._cancel: CancellationQuery | None = None
        self._round_index = 0
        self._accumulated: dict[int, NDArray[np.int64]] | None = {}
        self._decimated = {}
        self._poll_pending = False
        self._statistics: IntegratedRound | None = None
        self._statistics_copier = StatisticsCopier()
        self._raw_request: AcquireRequest | None = None

    def install_request(
        self, request: AcquireRequest, *, cancel: CancellationQuery | None = None
    ) -> None:
        """Admit detached controls only when every used channel is wired.

        request is borrowed until release_request. Validate every execution's
        generator and ADC routes before retaining it or invoking the backend.
        cancel supplies read-only cancellation for numeric execution and pacing
        in every round. None disables it. The query is borrowed until release_request.
        ValueError identifies an unbound generator's source module/channel, or
        an unbound generator/ADC route. This method does not generate signals.
        """
        bound_gens = {gen for gen, _ in self.routes}.union(self._drive_generators)
        for template in request.templates:
            for event in template.events:
                if np.any(event.active) and event.gen_ch not in bound_gens:
                    raise ValueError(
                        f"{event.source!r} generator {event.gen_ch} is not bound"
                    )
            for window in template.readouts:
                if any(
                    (int(gen), window.channel) not in self.routes
                    for gen in np.unique(window.generator_channels)
                ):
                    raise ValueError("program uses an unbound generator/ADC route")
        self._request = request
        self._cancel = cancel
        self.binding.last_request = request
        self._round_index = 0
        self._poll_pending = False

    def release_request(self) -> None:
        """Clear the installed controls and cancellation query, keeping results."""
        self._request = None
        self._cancel = None
        self._poll_pending = False

    def run_round(self, *, require_raw: bool = False) -> IntegratedRound | RoundSignals:
        """Execute the next installed round and detach/validate its numeric result.

        Integrated results stay compact by default. Set require_raw for an
        integrated consumer that needs full shots this round. Both integrated
        paths validate and check Stop before settlement, publication or index
        advance. Copy those cached arrays with copy_integrated_raw. Decimated
        signals always populate their transport buffers, including when Stop
        interrupts pacing after a successful solve.
        Absent request raises RuntimeError; invalid mode or backend data raises
        ValueError. A busy clock raises RuntimeError. Cancelled from numeric
        work or an integrated Stop propagates without replacing
        completed buffers or advancing the index.
        """
        request = self._request
        if request is None:
            raise RuntimeError("simulation has no active acquisition request")
        if require_raw:
            result = self._run_required_raw(request)
        else:
            with self.binding.sampling_transport(
                request, self._round_index, cancel=self._cancel
            ) as borrowed:
                if isinstance(borrowed, IntegratedRound):
                    result = self._detach_statistics(request, borrowed)
                else:
                    result = borrowed
                    self._accumulated, self._decimated = pack_signals(request, result)
                    self._statistics = None
                    self._raw_request = None
            if isinstance(result, IntegratedRound):
                self._publish_integrated(request, result, raw=None)
        self._poll_pending = False
        self._round_index += 1
        return result

    def _run_required_raw(self, request: AcquireRequest) -> IntegratedRound:
        if request.mode != "integrated":
            raise ValueError("required raw shots need an integrated request")
        cancel = self._cancel
        with self.binding.sampling_required_raw(
            request, self._round_index, cancel=cancel
        ) as borrowed:
            result = self._detach_statistics(request, borrowed)
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            raw = self.binding.materialize_raw(request, result.raw, cancel=cancel)
        self._publish_integrated(request, result, raw=raw)
        return result

    def _detach_statistics(
        self, request: AcquireRequest, result: IntegratedRound
    ) -> IntegratedRound:
        return IntegratedRound(
            self._statistics_copier.copy(request, result.statistics), result.raw
        )

    def _publish_integrated(
        self,
        request: AcquireRequest,
        result: IntegratedRound,
        *,
        raw: dict[int, NDArray[np.int64]] | None,
    ) -> None:
        self._statistics = result
        self._raw_request = request
        self._accumulated, self._decimated = raw, {}

    def copy_integrated_raw(self) -> dict[int, NDArray[np.int64]]:
        """Copy published integrated shots in QICK loop layout without sampling.

        Buffers are writable and independent of the SoC. Raise RuntimeError
        if no integrated raw has been materialized for the retained round.
        """
        if self._statistics is None or self._accumulated is None:
            raise RuntimeError("no materialized integrated raw shots")
        return {ch: values.copy() for ch, values in self._accumulated.items()}

    def start_tproc(self) -> None:
        self.run_round()

    def start_readout(self, total_shots, counter_addr, ch_list, reads_per_shot) -> None:
        """Run one integrated round synchronously, including required raw shots.

        total_shots must equal the product of the installed request's loop
        dimensions. ch_list and reads_per_shot must match its ADC channels and
        per-channel read counts in request order. counter_addr is ignored.

        On success poll_data can collect the round. No installed request raises
        RuntimeError; a wrong mode, layout or invalid backend data raises
        ValueError. Stop before publication raises Cancelled. Backend and raw
        sampling errors propagate without replacing the last completed round.
        """
        if self._request is None:
            raise RuntimeError("simulation has no active acquisition request")
        expected = [(w.channel, w.reads) for w in self._request.readouts]
        if (
            total_shots != prod(self._request.loop_dims)
            or list(zip(ch_list, reads_per_shot, strict=True)) != expected
        ):
            raise ValueError("QICK readout layout differs from simulation request")
        del counter_addr
        self.run_round(require_raw=True)
        self._poll_pending = True

    def poll_data(self, totaltime=0.1, timeout=None):
        """Collect a pending start_readout result once without waiting.

        totaltime and timeout are ignored. Return [] if there is no pending
        result for the installed request. Otherwise return one
        (total_shots, (arrays, {})) tuple inside a list, where arrays are
        writable int64 IQ copies in request ADC order, shaped
        (total_shots * reads_per_shot, 2) for each channel.
        """
        del totaltime, timeout
        if not self._poll_pending or self._request is None:
            return []
        self._poll_pending = False
        assert self._accumulated is not None
        return [
            (
                prod(self._request.loop_dims),
                (
                    [
                        self._accumulated[w.channel].reshape(-1, 2).copy()
                        for w in self._request.readouts
                    ],
                    {},
                ),
            )
        ]

    def get_tproc_counter(self, addr: int) -> int:
        del addr
        return 2**31 - 1

    def get_decimated(self, ch, address, length):
        return self._decimated[ch][address : address + length].copy()

    def get_accumulated(self, ch, address, length):
        if self._accumulated is None:
            if self._raw_request is None or self._statistics is None:
                raise RuntimeError("raw transport requires a retained round request")
            self._accumulated = self.binding.materialize_raw(
                self._raw_request, self._statistics.raw
            )
        return self._accumulated[ch].reshape(-1, 2)[address : address + length].copy()

    def stop_tproc(self, *args, **kwargs) -> None: ...
    def start_src(self, *args, **kwargs) -> None: ...
    def reload_mem(self, *args, **kwargs) -> None: ...
    def clear_tproc_counter(self, *args, **kwargs) -> None: ...
    def prepare_round(self, *args, **kwargs) -> None: ...
    def cleanup_round(self, *args, **kwargs) -> None: ...
    def load_bin_program(self, *args, **kwargs) -> None: ...
    def load_envelope(
        self, ch: int, data: Sequence[Sequence[int]] | NDArray[np.int16], addr: int
    ) -> None:
        """Validate a DAC upload without retaining or transferring it.

        data contains int16 I/Q sample pairs (or QICK's list transport form).
        addr and caller-supplied generator maxlen are measured in samples.
        Raise RuntimeError when addr + sample count exceeds that capacity,
        matching the QICK arbitrary-envelope driver; equality is allowed.
        """
        maxlen = self["gens"][ch]["maxlen"]
        if len(data) + addr > maxlen:
            raise RuntimeError(
                f"generator {ch}: buffer length must be {maxlen} samples or less."
            )

    def load_weights(self, *args, **kwargs) -> None: ...
    def load_pulse(self, *args, **kwargs) -> None: ...
    def load_pulses(self, *args, **kwargs) -> None: ...
    def set_nyquist(self, *args, **kwargs) -> None: ...
    def set_mixer_freq(self, *args, **kwargs) -> None: ...
    def config_mux_gen(self, *args, **kwargs) -> None: ...
    def configure_readout(self, *args, **kwargs) -> None: ...
    def config_mux_readout(self, *args, **kwargs) -> None: ...
    def config_avg(self, *args, **kwargs) -> None: ...
    def config_buf(self, ch: int, address: int = 0, length: int = 1) -> None:
        """Validate a decimated capture window without configuring hardware.

        address is the first capture's sample address. QICK's buffer driver
        does not range-check it. length is the sample count and must be strictly
        smaller than the caller-supplied readout buf_maxlen; otherwise raise
        RuntimeError. Integrated acquisition does not use this raw-buffer limit.
        """
        del address
        maxlen = self["readouts"][ch]["buf_maxlen"]
        if length >= maxlen:
            raise RuntimeError(
                f"requested length={length} longer or equal to decimated buffer size={maxlen}"
            )

    def enable_buf(self, *args, **kwargs) -> None: ...
