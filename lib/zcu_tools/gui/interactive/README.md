# Shared interactive analysis

**讀者：** framework-dev。共用互動分析的 state、Undo 與命令契約。

This Qt-free module owns detached state, owner-loop publication, subscriptions,
single-level undo, typed actions and command declarations for GUI applications.
Application services own sessions and terminal operation settlement.
Frontends own pointer preview and presentation, not a second committed state.
Domain plugins supply state, actions and terminal validation.

Session undo consumes the snapshot before the last successful commit.
It does not create redo. When an external change makes that snapshot invalid,
the owner can call `Session.clear_undo()` without replacing the current state.
Closed input rejects mutations; disposal rejects reads.
Measure uses the shared contracts without changing its wire commands.

`SharedFluxPickPlugin` supplies two actions for Measure and fluxdep.
`set_lines` installs `(half, integer)` in device units and rejects nonfinite or
coincident positions. `conjugate` toggles translation of the pair on a line move.
Frontends apply the minimum spacing only during pointer drags; the `move_line`
command does not push lines apart. Swap and single-flight Auto Align use
`set_lines`. Auto Align installs positions against the latest snapshot, retains
its current flags, and ignores closed input. Terminal validation uses the same
line rule; the injected app binding constructs the result.
