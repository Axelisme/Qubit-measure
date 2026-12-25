"""Single synchronous simulation entry ahead of the original acquisition mixins."""

from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from inspect import Signature, signature
from threading import Event
from typing import Literal, overload
from weakref import proxy

import numpy as np
from numpy.typing import NDArray
from qick.asm_v2 import AveragerProgramV2
from qick.qick_asm import AcquireMixin

from zcu_tools.program.acquisition import (
    CancelFlagProtocol,
    ImproveAcquireMixin,
    ShotResult,
    StoppedPartialAcquireError,
)
from zcu_tools.progress_bar import make_pbar
from zcu_tools.simulate.boundary import (
    AcquireRequest,
    AcquisitionMode,
    CancellationQuery,
    Cancelled,
    RoundStatistics,
)

from ..ir import CompiledStream, IRCompileMixin
from ._native_compile import NativeCompileObserver
from .binding import SimulationBinding
from .result import IntegratedRound, RawShots
from .soc import SimulationSoc

# One unbound callable and its metadata, never an acquiring program instance.
_acquire_signature: tuple[Callable[..., object], Signature] | None = None


def _integrated_signature() -> Signature:
    global _acquire_signature
    acquire = AcquireMixin.acquire
    cached = _acquire_signature
    if cached is None or cached[0] is not acquire:
        cached = (acquire, signature(acquire))
        _acquire_signature = cached
    return cached[1]


def _reject_stepping(options: dict[str, object]) -> None:
    if options.get("step_rounds"):
        raise ValueError("simulation does not support step_rounds=True")


class SimulationAcquireMixin(AveragerProgramV2):
    """Add simulation to a QICK 0.2.436 AveragerProgramV2.

    List this mixin before the original program base. Keep QICK's constructor
    and program definition. Pass the paired SimulationSoc to acquire or
    acquire_decimated for simulation; other SoCs use QICK's normal transport.
    Simulation rejects stepped acquisition and unsupported compiled operations.
    """

    _simulation_active: bool = False
    _simulation_raw: tuple[SimulationBinding, AcquireRequest, RawShots] | None = None
    _deferred_raw_notifications: list[Callable[[], None]] | None = None

    _native_observer: NativeCompileObserver | None = None
    # The compiled inputs of the latest acquire and the request decoded from them.
    _last_decode: tuple[tuple[object, ...], AcquireRequest] | None = None

    def _init_declarations(self) -> None:
        # QICK starts every actual compile here, including one that later fails.
        self._last_decode = None
        super()._init_declarations()

    def compile(self) -> None:
        """Compile normally and keep simulation buffers out of QICK ownership cycles."""
        super().compile()
        if not self._simulation_active and self._simulation_raw is None:
            return
        # QICK's managers and pulses only borrow their owning program. Strong
        # back-references would keep its last raw buffers until cyclic GC.
        owner = proxy(self)
        for manager in (*self._gen_mgrs, *self._ro_mgrs):
            if manager is not None:
                manager.prog = owner
        for pulse in self.pulses.values():
            pulse.prog = owner

    def make_program(self) -> None:
        """Run the QICK shell builder and observe native body, control and loops."""
        if isinstance(self, IRCompileMixin):
            super().make_program()
            return
        observer = NativeCompileObserver()
        body = self._body
        original = vars(self).get("_body")

        def observed_body(cfg) -> None:
            self.append_macro(observer.boundary("body_start"))
            first = len(self.macro_list)
            body(cfg)
            observer.mark_body_control(self, first)
            self.append_macro(observer.boundary("body_end"))

        # QICK 0.2.436 offers no hooks around its _body call. Observe the
        # normal invocation on this instance, without replaying author code.
        self._body = observed_body
        try:
            super().make_program()
        finally:
            if original is None:
                del self._body
            else:
                self._body = original
        observer.mark_loops(self)
        self._native_observer = observer

    def _add_label(self, label: str) -> None:
        super()._add_label(label)
        if self._native_observer is not None:
            self._native_observer.label(label, self.p_addr)

    def simulation_compiled_stream(self) -> CompiledStream:
        """Return detached records for the current compile, without rerunning it.

        Raise ValueError if the native QICK shell was not observed. Unsupported
        lowered instructions and invalid structural markers fail when decoded.
        """
        if isinstance(self, IRCompileMixin):
            return self.compiled_stream
        observer = self._native_observer
        if observer is None:
            raise ValueError("native QICK compilation has no structural observations")
        return observer.stream(self)

    def _acquire_entry(
        self, soc: SimulationSoc, *args, **kwargs
    ) -> list[NDArray[np.float64]] | None:
        options = self._integrated_options(soc, *args, **kwargs)
        with self._simulation_call(soc, "integrated", kwargs):
            return self._acquire_integrated(soc, **options)

    def _integrated_options(
        self, soc: SimulationSoc, *args, **kwargs
    ) -> dict[str, object]:
        # QICK owns the native positional API and invalid-argument checks.
        options = _integrated_signature().bind(self, soc, *args, **kwargs).arguments
        _reject_stepping(options)
        del options["self"], options["soc"]
        return options

    def _acquire_integrated(
        self, soc: SimulationSoc, **options
    ) -> list[NDArray[np.float64]]:
        # options has already been bound to QICK's acquisition signature.
        rounds = options.get("rounds", 1)
        params = {
            "type": "accumulated",
            "soc": soc,
            "start_src": options.get("start_src", "internal"),
            "rounds_remaining": rounds,
            "remove_offset": options.get("remove_offset", True),
            "hidereps": True,
            "threshold": options.get("threshold"),
            "angle": options.get("angle"),
        }
        if options.get("extra_args") is not None:
            params.update(options["extra_args"])
        self.acquire_params = params
        if (
            self.counter_addr is None
            or self.loop_dims is None
            or self.avg_level is None
        ):
            raise RuntimeError("data dimensions must be defined before acquire")
        self.acc_buf = None
        self._simulation_raw = None
        self.rounds_buf = []
        self.stats = []
        # QICK compiles before loading envelopes. Simulation consumes the same
        # compiled buffers directly and has no DAC/weight transport to upload.
        self.config_all(soc, load_envelopes=False, load_mem=False)
        if options.get("load_envelopes", True):
            self._validate_simulation_uploads(soc)
        self._prepare_statistics_averaging()
        self.rounds_pbar = make_pbar(
            total=rounds, disable=not options.get("progress", True), leave=False
        )
        try:
            self.prepare_round()
            while self.finish_round():
                self.prepare_round()
            result = self.finish_acquire()
            if result is None:
                raise RuntimeError("simulation acquisition returned no result")
            return result
        finally:
            self.rounds_pbar.close()

    def _requires_raw(self) -> bool:
        return self.acquire_params["threshold"] is not None

    def _prepare_statistics_averaging(self) -> None:
        assert self.acquire_params is not None
        assert self.loop_dims is not None
        params = self.acquire_params
        self._simulation_needs_raw = self._requires_raw()
        self._simulation_normalization: list[tuple[int | None, float | None]] = []
        for ch, ro in self.ro_chs.items():
            length = None if ro["edge_counting"] else ro["length"]
            offset = (
                self._ro_offset(ch, ro.get("ro_config"))
                if length is not None and params["remove_offset"]
                else None
            )
            self._simulation_normalization.append((length, offset))
        # Compact sums omit reps and end in (read, IQ). Moving reads first is
        # a fixed transpose, independent of the values returned in each round.
        point_ndim = len(self.loop_dims) - 1
        self._simulation_average_axes = (point_ndim, *range(point_ndim), point_ndim + 1)

    def _validate_simulation_uploads(self, soc: SimulationSoc) -> None:
        for channel, envelopes in enumerate(self.envelopes):
            contents = envelopes["envs"]
            if not isinstance(contents, dict):
                raise ValueError("compiled generator envelope table is missing")
            for pulse in contents.values():
                if pulse["data"].dtype != np.int16:
                    raise AssertionError("envelope data must have dtype int16")
                soc.load_envelope(channel, pulse["data"], pulse["addr"])

    def prepare_round(self) -> None:
        """Prepare simulated integrated rounds without QICK's raw-buffer clearing.

        All hardware and decimated calls retain the original QICK preparation.
        """
        params = self.acquire_params
        if (
            not isinstance(params["soc"], SimulationSoc)
            or params["type"] != "accumulated"
        ):
            super().prepare_round()
            return
        soc = params["soc"]
        soc.prepare_round()
        soc.start_src(params["start_src"])

    def finish_round(self) -> bool:
        """Complete the current round and return whether another is pending."""
        params = self.acquire_params
        if isinstance(params["soc"], SimulationSoc) and params["type"] == "accumulated":
            return self._finish_simulated_round(params["soc"])
        return super().finish_round()

    def _finish_simulated_round(self, soc: SimulationSoc) -> bool:
        params = self.acquire_params
        needs_raw = self._simulation_needs_raw
        try:
            result = soc.run_round(require_raw=needs_raw)
        except Cancelled as error:
            return self._simulated_round_cancelled(error)
        # Both integrated paths have passed the installed Stop query before publication.
        if not isinstance(result, IntegratedRound):
            raise ValueError("integrated acquisition requires IntegratedRound")
        self._consume_integrated_result(soc, result)
        soc.cleanup_round()
        self.rounds_pbar.update()
        remaining = params["rounds_remaining"]
        if not isinstance(remaining, int):
            raise ValueError("rounds_remaining must be an integer")
        params["rounds_remaining"] = remaining - 1
        if remaining <= 1:
            self.rounds_pbar.close()
            return False
        return True

    def _simulated_round_cancelled(self, error: Cancelled, /) -> bool:
        raise error

    def _consume_integrated_result(
        self, soc: SimulationSoc, result: IntegratedRound
    ) -> None:
        assert self.acquire_params is not None
        assert self.rounds_buf is not None
        assert self.avg_level is not None
        assert self.loop_dims is not None
        request = soc.binding.last_request
        if request is None:
            raise RuntimeError("simulation round requires installed request")
        self._simulation_raw = (soc.binding, request, result.raw)
        if not self._simulation_needs_raw:
            self.acc_buf = None
            self.rounds_buf.append(
                self._average_statistics(result.statistics, request.reps)
            )
            return
        raw = soc.copy_integrated_raw()
        self.acc_buf = [raw[ch] for ch in self.ro_chs]
        self.rounds_buf.append(self._process_accumulated(self.acc_buf))

    def _average_statistics(
        self, result: RoundStatistics, reps: int
    ) -> list[NDArray[np.float64]]:
        averaged = []
        # SimulationSoc has validated and detached channels in request order.
        for ch, (length, offset) in zip(
            result.channels, self._simulation_normalization, strict=True
        ):
            avg = ch.sums / reps
            # Keep the two divisions and subtraction in their original order.
            if length is not None:
                avg /= length
                if offset is not None:
                    avg -= offset
            averaged.append(avg.transpose(self._simulation_average_axes))
        return averaged

    def get_raw(self) -> list[NDArray[np.int64]] | None:
        """Return last-round int64 QICK sums, materializing compact shots once.

        Deferred shots use the retained environment source, never a new backend call.
        Calls inside acquire contribute to its raw materialization time. Successful
        deferred materialization can publish a separate timing for the same acquire.
        Hardware and decimated data use QICK buffers.
        """
        if self.acc_buf is None and self._simulation_raw is not None:
            binding, request, source = self._simulation_raw
            notifications = self._deferred_raw_notifications
            raw = binding.materialize_raw(
                request,
                source,
                defer_notification=notifications.append
                if notifications is not None
                else None,
            )
            self.acc_buf = [raw[ch] for ch in self.ro_chs]
        return super().get_raw()

    @overload
    def acquire(
        self,
        soc: object,
        *,
        rounds: int = 1,
        step_rounds: Literal[False] = False,
        **kwargs: object,
    ) -> list[NDArray[np.float64]]: ...

    @overload
    def acquire(
        self,
        soc: object,
        *,
        rounds: int = 1,
        step_rounds: Literal[True],
        **kwargs: object,
    ) -> None: ...

    @overload
    def acquire(
        self,
        soc: object,
        *args,
        rounds: int = 1,
        **kwargs,
    ) -> list[NDArray[np.float64]] | None: ...

    def acquire(self, soc, *args, **kwargs) -> list[NDArray[np.float64]] | None:
        """Return native averaged IQ, preserving ADC declaration order.

        QICK threshold/angle projects normalized shots into excited fraction I
        and zero Q. True step_rounds prepares hardware and returns None;
        SimulationSoc rejects stepped calls with ValueError. Native argument,
        transport and backend errors propagate. Compact simulation statistics
        are averaged without calling private QICK processing overrides such as
        _process_accumulated or _average_buf. Threshold projection still uses
        raw shots, as do the framework mask and reducer paths. The framework's
        acquisition mixin also handles round hooks and early Stop.
        """
        if not isinstance(soc, SimulationSoc):
            self._simulation_raw = None
            return super().acquire(soc, *args, **kwargs)
        return self._acquire_entry(soc, *args, **kwargs)

    @overload
    def acquire_decimated(
        self,
        soc: object,
        *,
        rounds: int = 1,
        step_rounds: Literal[False] = False,
        **kwargs: object,
    ) -> list[NDArray[np.float64]]: ...

    @overload
    def acquire_decimated(
        self,
        soc: object,
        *,
        rounds: int = 1,
        step_rounds: Literal[True],
        **kwargs: object,
    ) -> None: ...

    @overload
    def acquire_decimated(
        self, soc: object, *args, rounds: int = 1, **kwargs
    ) -> list[NDArray[np.float64]] | None: ...

    def acquire_decimated(
        self, soc, *args, **kwargs
    ) -> list[NDArray[np.float64]] | None:
        """Return decimated IQ for omitted/False step_rounds.

        True prepares hardware and returns None; SimulationSoc rejects stepped
        calls with ValueError. The result averages matching traces over the
        requested rounds. A backend Cancelled propagates to native callers.
        The framework returns the average of completed traces instead, or raises
        StoppedPartialAcquireError if no round completed. Other argument,
        transport and backend errors propagate.
        """
        if not isinstance(soc, SimulationSoc):
            self._simulation_raw = None
            return super().acquire_decimated(soc, *args, **kwargs)
        if args:
            bound = signature(AcquireMixin.acquire_decimated).bind_partial(
                self, soc, *args
            )
            _reject_stepping(bound.arguments)
        _reject_stepping(kwargs)
        with self._simulation_call(soc, "decimated", kwargs):
            self._simulation_raw = None
            return super().acquire_decimated(soc, *args, **kwargs)

    def _simulation_cancel(self, _kwargs) -> CancellationQuery | None:
        return None

    def _simulation_request(
        self, soc: SimulationSoc, mode: AcquisitionMode, sequence: int
    ) -> AcquireRequest:
        """Decode this Program, or reuse its last decode when no input changed."""
        from ._request_inputs import compiled_inputs
        from .compiled import build_compiled_request

        binding = soc.binding
        self.compile()
        # Take the last decode out first, so any failure below leaves none to reuse.
        last, self._last_decode = self._last_decode, None
        inputs = compiled_inputs(
            self, self.simulation_compiled_stream(), mode, soc.routes
        )
        if last is not None and last[0] == inputs:
            request = replace(
                last[1],
                root_seed=binding.root_seed,
                sequence=sequence,
                rng_version=binding.rng_version,
            )
        else:
            last = None  # Release the old controls before decoding new ones.
            request = build_compiled_request(
                self, mode, binding, sequence, routes=soc.routes
            )
        self._last_decode = (inputs, request)
        return request

    @contextmanager
    def _simulation_call(
        self, soc: SimulationSoc, mode: AcquisitionMode, kwargs: dict[str, object]
    ) -> Generator[None]:
        if self._simulation_active:
            raise RuntimeError("simulation acquisition is already active (reentry)")
        # A default flag for the rounds is not a caller-provided Stop query.
        has_stop_query = kwargs.get("cancel_flag") is not None
        cancel = self._simulation_cancel(kwargs)
        with ExitStack() as stack:
            try:
                sequence = stack.enter_context(
                    soc.binding.acquire(cancel=cancel if has_stop_query else None)
                )
            except Cancelled as error:
                if cancel is None:
                    raise
                raise StoppedPartialAcquireError(
                    "acquire stopped before the first round completed"
                ) from error
            self._simulation_active = True
            try:
                with soc.binding.compiling():
                    request = self._simulation_request(soc, mode, sequence)
                soc.install_request(request, cancel=cancel)
                yield
            finally:
                soc.release_request()
                self._simulation_active = False


class FrameworkSimulationAcquireMixin(SimulationAcquireMixin, ImproveAcquireMixin):
    """Compose simulation rounds with the framework's Stop and shot processing."""

    def _acquire_entry(
        self, soc: SimulationSoc, *args, **kwargs
    ) -> list[NDArray[np.float64]] | None:
        _reject_stepping(kwargs)
        if args:
            self._check_positional_stepping(soc, args)
        with self._simulation_call(soc, "integrated", kwargs):
            # Let the framework's modifiers populate extra_args before QICK binding.
            return super(SimulationAcquireMixin, self).acquire(soc, *args, **kwargs)

    def _check_positional_stepping(
        self, soc: SimulationSoc, args: tuple[object, ...]
    ) -> None:
        # The framework adds its own options. Preflight only stepping; other
        # positional binding errors still belong to the configured acquire.
        try:
            bound = _integrated_signature().bind_partial(self, soc, *args)
        except TypeError:
            return
        _reject_stepping(bound.arguments)

    def _acquire_configured(
        self, soc, *args, **kwargs
    ) -> list[NDArray[np.float64]] | None:
        if not isinstance(soc, SimulationSoc):
            return super()._acquire_configured(soc, *args, **kwargs)
        options = self._integrated_options(soc, *args, **kwargs)
        return self._acquire_integrated(soc, **options)

    def _requires_raw(self) -> bool:
        return (
            self.has_shot_mask_sources
            or self._shot_reduction is not None
            or super()._requires_raw()
        )

    def _simulation_cancel(self, kwargs) -> CancellationQuery:
        cancel_flag = kwargs.get("cancel_flag")
        if cancel_flag is None:
            cancel_flag = Event()
            kwargs["cancel_flag"] = cancel_flag
        return cancel_flag

    def finish_round(self) -> bool:
        """Complete one round, then run the framework's Stop and hook logic."""
        return super(SimulationAcquireMixin, self).finish_round()

    def _finish_accumulated_round(self, cancel_flag: CancelFlagProtocol) -> bool:
        soc = self.acquire_params["soc"]
        if not isinstance(soc, SimulationSoc):
            return super()._finish_accumulated_round(cancel_flag)
        return self._finish_simulated_round(soc)

    def _simulated_round_cancelled(self, _error: Cancelled, /) -> bool:
        return self._stop_interrupted_round()

    def _finish_decimated_round(self) -> bool:
        soc = self.acquire_params["soc"]
        if not isinstance(soc, SimulationSoc):
            return super()._finish_decimated_round()
        try:
            return super()._finish_decimated_round()
        except Cancelled:
            return self._stop_interrupted_round()

    def get_shot_result(self) -> ShotResult | None:
        """Return visible raw shots and mask for the retained integrated round.

        As in the base getter, no retained raw returns None; a missing required
        mask raises RuntimeError. Publish newly materialized deferred timing only
        if the getter builds the shot result successfully.
        """
        if (
            self._simulation_raw is None
            or self.acc_buf is not None
            or self._deferred_raw_notifications is not None
        ):
            return super().get_shot_result()

        notifications: list[Callable[[], None]] = []
        self._deferred_raw_notifications = notifications
        try:
            result = super().get_shot_result()
        finally:
            self._deferred_raw_notifications = None
        if result is not None:
            for notify in notifications:
                notify()
        return result
