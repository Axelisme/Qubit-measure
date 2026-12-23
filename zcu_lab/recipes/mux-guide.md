# Mux recipes

**Readers:** operator, agent. Run mux resonator, qubit and DC flux recipes, save results and review calibration proposals. All use the [terminal reply contract](../../lib/zcu_tools/mcp/measure/tools_recipes.py) with `status`, the authored `report` and `runs`.

## mux_onetone

`mux_onetone` opens `mux/onetone` for a common-offset resonator scan.
It does not require qubit drives. For qubit-drive inputs and reports, see [Choose inputs](#choose-inputs) and [Read conditions and results](#read-conditions-and-results).

| Input | Meaning | If omitted |
| --- | --- | --- |
| `target` | MuxGroup for this Open or Reset | Use the current `$mux` alias |
| `reuse_tab_id` | Idle matching tab to Reset | Open a new tab |
| `participants` | Unique original readout indices in execution order | Keep Active tones |
| `df` | `{start, stop}` common offset in MHz, added to each base frequency | Keep the Form range |
| `n` | Shared offset point count, at least two | Keep Expts |
| `reps`, `rounds` | Positive acquisition counts | Keep Form values |
| `model_type` | Resonator model: `hm`, `t` or `auto` | Keep analysis settings |
| `fit_bg_amp_slope`, `fit_bg_phase_curvature` | Fit the background slope or phase curvature | Keep analysis settings |
| `edelay` | Manual cable-delay seed in inverse MHz | Keep analysis settings |
| `overrides` | Ordered edits with a `path` array and one of `value`, `select`, or `command` | No extra edits |

Indices address the complete captured readout list, not display labels or
current global aliases. Empty, duplicate, negative and out-of-range indices
return field errors before acquisition.
The Form chooses captured sources at Open or Reset. The recipe sets participants,
df/n and counts, then applies overrides in order and calls `check_ready()`.
Omission retains a Form input. Explicit null clears it, including range bounds.
Analysis inputs also retain settings when omitted; null goes to the analysis owner.
Null has the same effect as omission for each of `target` and `reuse_tab_id`.

Analyze reports each original index, bound name, display label, frequency,
kappa, fit_quality, and any per-tone failure. `resonators_diagnostic` explains
missing identity bindings; it does not discard module proposals. Labels may
repeat and do not establish identity. Fits retain native analysis order.
The recipe asks before applying only selected proposals and saves once after
acquisition. Skipping writes nothing. `writeback_applied` records confirmed
applied items, not merely an accepted answer.

Read the [adapter guide](../v2/mux/onetone/guide.md) for source defaults,
fit diagnostics, timing checks and proposal destinations.

## Mux flux maps

The flux-map recipes open the matching flat-cfg adapters and take original
full-tone indices as participants. `mux_onetone` uses the same index contract for its readout list.

| Recipe | Frequency input | DC input |
| --- | --- | --- |
| `mux_onetone_flux_global` | `df:{start,stop}` common MHz offsets, `n` | `flux:{start,stop}` coil native values, `flux_n` |
| `mux_onetone_flux_local` | `df:{start,stop}` common MHz offsets, `n` | `flux_sweeps:[{start,stop}]` native local values, `flux_n` |
| `mux_twotone_flux_global` | `sweeps:[{start,stop}]` absolute MHz per drive, `n` | `flux:{start,stop}` coil native values, `flux_n` |
| `mux_twotone_flux_local` | `sweeps:[{start,stop}]` absolute MHz per drive, `n` | `flux_sweeps:[{start,stop}]` native local values, `flux_n` |

Both list inputs cover every original tone, including nonparticipants, in full
group order. Neither accepts a per-tone point count. `n` sets
`df.n` in onetone or `expts` in twotone.
`flux_n` sets `flux.n` globally or `flux_expts` locally.
Range editors derive the core SweepCfg step and expts. Counts must be positive;
a one-point scan requires equal bounds. Analysis needs at least two completed
DC points.

`target` overrides `$mux` for this Open or Reset without editing aliases. Omit it or pass null to use the current alias. Set `reuse_tab_id` independently to reset an idle matching tab; omit it or pass null to open a new tab. `participants` is an optional ordered list of unique original
tone indices. Omission retains the Form selection; null clears it.
The Form chooses sources. Range/count edits follow, then `overrides` applies last.
Use [`draft_describe`](../../lib/zcu_tools/mcp/measure/operations.md#tab-cfg-協定) to find edit paths and original full-list positions. Omitted inputs keep
Form values; null clears them. All readout identities must validate before Run.
Drive/sweep values validate only for selected tones, and inactive drafts stay
in the form. A range list with the wrong length returns `needs_parameters` with
the missing or extra original positions before acquisition.

`flux_unit` optionally labels A, V or native. Omission keeps the label; null clears it.
The device owner checks it against each selected source. No values are rescaled.
Global source identity starts at the captured `$mux.flux_dev`; local sources
start at each captured `Q.flux_dev`. Use overrides for intentional device,
averaging or timing edits. There is no nested `spectrum` cfg.

For example, a three-Q group can scan Q3 then Q1 with this onetone global input.
The numeric bounds are illustrative, not device limits or known calibration.

```json
{
  "target": "MG",
  "participants": [2, 0],
  "df": {"start": -2.0, "stop": 2.0},
  "n": 31,
  "flux": {"start": -0.01, "stop": 0.01},
  "flux_n": 21,
  "flux_unit": "A",
  "flux_half": {"Q3": 0.004},
  "flux_integer": {"Q3": -0.002},
  "overrides": [
    {"path": ["reps"], "value": 10},
    {"path": ["rounds"], "value": 1}
  ]
}
```

Each analysis uses the selected Q's original tone index, so Q3/Q1 is 2/0, not 0/1.
`flux_half` and `flux_integer` are optional Q-name-to-native-value maps. Keys
must name final selected participants. A Q or line that is left out uses its
Run-captured calibration, moved by whole periods to lie near the scan center.
A given value is used as it is. Neither changes Run cfg or calibration.
`auto_align` and `align_signal` apply to every Q: `auto_align=false` takes the
positions as the half and integer flux without searching, and
`align_signal="magnitude"` compares magnitude instead of complex IQ. See
[Place flux lines](../v2/operator-workflow.md#place-flux-lines).

### Starting with missing calibration

1. With blank kickstart wiring, use onetone first. Supply deliberate global
   `flux` or full-list local `flux_sweeps` when DC calibration is missing.
   Complete required resonator frequencies, mixer and readout timing using
   Form selectors and final overrides. Wiring and nominal values alone do not make
   the Form valid. Do not infer bounds from simulator internals.
2. With frequencies but no readout slot, opening the tab or choosing Defaults creates the captured
   template. Onetone seeds ADC window 1 µs and gain 0.1. Missing linewidths or
   group flight time leave trigger and pulse length required. Twotone requires
   readout pulse length and ADC duration; it also requires every drive and MHz
   range. Supply full-list `sweeps` if frequency/linewidth calibration is absent.
3. With a readout slot, confirm its captured contents and remaining errors.
   Onetone copies group tones and applies ringup timing; twotone keeps the slot.
   Slot existence does not prove complete drives, frequency bounds or DC bounds.
   Local bounds derive from each Q's captured flux mapping and other devices' detached values. Global bounds
   use the union of all initial participants' actual intervals for the group's flux_dev. Missing
   calibration keeps endpoints required. Selection changes do not recompute seeds.
4. For an agent recipe, pass explicit missing inputs in the shapes above.
   `needs_parameters` includes owner paths and reasons. Fix those fields rather
   than retrying Run unchanged. Use `draft_read` with the tab target to inspect
   input, values, errors and diagnostics. These distinguish missing calibration
   from an invalid source.

Open and Defaults capture fresh sources. Refresh preserves authored inputs,
explicit selections and resolved seeds; it does not refill defaults. After
changing aliases, library or calibrations, choose Defaults to use them. Defaults discards
unsaved Form edits. All four forms show participants, tone identities, modules,
frequency/DC scans, averaging, then timing. Frequency labels use MHz, timing
uses µs except settle in s, and DC coordinates use the chosen flux_unit.
Seed descriptions expose source paths and mark generated candidates
uncalibrated. A captured slot is not marked measured merely because it exists.

### Analysis and selected writeback

After the single acquisition, the recipe analyzes one participant after another
in acquisition order. Every Q is sent both guesses. A guess that was not given
is sent as null, so the owner uses that Q's Run capture instead of the previous
Q's value.

If both lines are placed, the recipe asks about that Q's proposals. Otherwise it
asks nothing, puts the reason in that Q's `alignment_failure` and goes on with
the next Q. The reason is null when a guess was missing and the Run captured no
calibration, so only the map was drawn. The data is saved in either case. The
tab keeps only the figure of the Q analyzed last. To see the map of another Q,
use `tab_analyze(tab, params={"tone": 1, "integer_guess": null, "half_guess": null})`.
Then place its lines with
`tab_analyze(tab, params={"tone": 1, "integer_guess": …, "half_guess": …, "auto_align": false})`.
A writeback question includes a request ID and proposals for the qubit that
just completed. Call `answer_and_wait` with that request ID to continue.

Review the figure and each proposal's qubit and destination. List the IDs to
apply in `answer.selections` and include any overrides. To decline, set
`answer.accepted=false` and use empty selections. The recipe reports
`writeback_applied` from confirmed owner receipts.
Both global and local analysis propose `<Q>.flux.period.<scanned device>` and
a separate, default-selected `<Q>.flux.offset`. Global uses cfg.flux_dev; local
uses that Q's selected device. With no stored offset and no other device's
period, writeback sets the direction to put the offset in [0, 0.5], taking
positive at either endpoint. The scanned device's stored period does not
change this rule. With a stored offset, writeback uses the nearest integer
branch. It keeps a stored direction or picks the closer offset for a new
device, taking positive if tied. With no stored offset but another device's
period, writeback takes the offset modulo one and keeps a stored direction
or takes positive for a new device.

When the period note lists two offsets, changing the proposed sign also means
entering the other offset listed in the note. Without that note, keep the
proposed sign. To reverse a stored direction, change the sign of that period
in the component, run the fluxdep scan again, and calibrate from the new Run.

Other values come from the Run snapshot; the swept value is replaced by half_fit
once. Missing devices contribute zero and keep their periods. The offset note
lists every other present calibrated device's value and contribution, including
zero values. Other periods stay unchanged. Each analysis also proposes an
ordinary raw-fit record with devices and the original `{offset, period}` Run
frame. The historical Run or Load capture resolves values and aliases; [Apply writes to the currently active document set](../../lib/zcu_tools/gui/app/measure/writeback/README.md#apply).

The half/integer recipe inputs and report fields are native DC positions,
not component schema fields. Component v3 stores `flux: {offset, period}` and
uses `flux_dev` only as the default control device. Missing offset or selected
period leaves required sweep bounds blank. A missing default device leaves the
device field required. The independent [Fluxdep app's optional writeback](../../docs/adr/0082-component-flux-frame.md#量測-writeback-與獨立分析匯出) does not change the component offset.

The report retains completed Q rows in participant order, original index, Q,
native flux_half/flux_integer/flux_period, alignment_failure and per-Q
writeback_applied.
A GUI fitting failure reaches the recipe as an [RPC operation error](README.md#analyze問答與取消), not the fitter's exception type.
Descendant analysis cancellation without a result still returns
`AnalysisResult.result=None`. That branch stops later analyses, reports the
cancellation reason in analysis_failure and keeps earlier rows.
Save runs once in the finalizer
after acquisition returns, including analysis or writeback errors. Repeated
Primary analysis replaces the previous pane, so Save contains raw maps and the
owner's current completed artifacts, not a promise of one saved pane per Q.
The report retains earlier Q outcomes.

A stopped map retains completed DC points; an interrupted DC point has no complete spectrum. Analysis still needs at least two complete DC points. Native data preserves tone-major three-dimensional IQ and DC/MHz coordinates.
Labber exports this independent grid as one two-dimensional log per tone,
slicing along the first axis and storing all logs in the same file. The reader
returns each two-dimensional slice without reconstructing the three-dimensional
array. Inspect per-output statuses in `runs`; outputs can fail independently,
so native success and Labber failure can coexist. Recipe completion is not
proof that every output saved.

Adapter details and GUI paths are in the
[onetone global](../v2/mux/onetone_flux_global/guide.md),
[onetone local](../v2/mux/onetone_flux_local/guide.md),
[twotone global](../v2/mux/twotone_flux_global/guide.md) and
[twotone local](../v2/mux/twotone_flux_local/guide.md) guides.

## Before running

Open an entry and point. Bind `$mux` to a MuxGroup containing the complete ordered
qubit and resonator lists. Each qubit must refer to its matching resonator.
Connect the SoC and any devices needed for the measurement in an authorized
acquisition environment. Recipes do not establish those connections.

A frequency writeback changes `Q*.freq`, not an existing pulse library module.
After accepting a frequency correction, recalibrate the pulse at the new
frequency, for example with Rabi or zigzag. Check the recalibrated gain and
length, save the new numeric pulse module and select it for later experiments.
Changing only the pulse frequency does not calibrate its gain or length.
Pulse modules can come from calibration writeback, New with a template, or
[a library file edit followed by reload](../../lib/zcu_tools/mcp/measure/operations.md#point-檔案讀寫).
Library entries store numbers; creation-time expressions do not stay
bound to future calibration changes. Choose Defaults in downstream tabs to capture the new
module selection. Historical Run/Load sources retain their original pulses.

Check the group's readout module, drive channels and power before running.
When `$mux.module.readout` is present, the Form uses that library module.
Without it, the Form starts with an inline mux template and group tones.
Complete its required fields before Run. The template is not a hardware-safe
preset.

Selected tones need valid drives. All tones need valid readout identities. Drives use
independent generators, separate from the readout generator. Choose a scan range
for the intended calibration. Recipes retain Form defaults where you omit an
input; they do not infer a new scan range.

Choose the recipe for the measurement:

- [Qubit two-tone spectrum](#mux_twotone_spectrum) scans drive frequency.
- [Amplitude Rabi](#mux_amp_rabi) scans drive gain.
- [Length Rabi](#mux_len_rabi) scans drive duration.
- [T1](#mux_t1) measures energy relaxation.
- [Ramsey](#mux_t2ramsey) measures free-evolution coherence.
- [Echo](#mux_t2echo) measures coherence with a refocusing pulse.
- [Single-shot GE](#mux_singleshot_ge) compares probe-off and probe-on IQ shots.

## Choose inputs

The qubit-drive recipes below accept the following controls and Form edits. Use the separate sections for [Mux OneTone](#mux_onetone) or [flux maps](#mux-flux-maps).

| Input | What to supply | If omitted |
| --- | --- | --- |
| `target` | MuxGroup component name, such as `MG3`, for this Open or Reset; does not edit saved aliases | Use the current `$mux` alias |
| `reuse_tab_id` | An idle matching tab to Reset | Open a new tab |
| `participants` | Nonempty, unique original tone indices in measurement order. Selects active drives and their corresponding mux readout tones. | Keep Reset defaults |
| `overrides` | Ordered edits with a `path` array and one of `value`, `select`, or `command` | No extra edits |

Explicit null clears a Form input. Null `participants` does not retain the
selection; it produces a missing selection. Null `target` or `reuse_tab_id`
retains the Open/Reset control behavior shown above. `overrides` cannot be null.

Selecting just one participant removes the other drives and their readout tones.
To keep the readout and turn off only a drive, keep the participant and set its
drive gain to zero. For Amp Rabi, set the swept gain bounds to zero, since the
sweep sets the pulse gain. For Echo, zero both the x90 and x180 gains without
changing their lengths, as in the [Echo control](../v2/mux/t2echo/guide.md#multi-tone-readout-control).
The onetone recipes have no qubit drives to select.

Analysis inputs go to the same Primary operation, not the measurement Form.
Omission retains that tab's analysis setting. Explicit null goes to the analysis
owner, which may reject it for a required setting. These inputs do not change
captured Run settings or writeback policy.

| Recipe | Analysis inputs |
| --- | --- |
| `mux_twotone_spectrum` | `model_type`: `lor` or `sinc` |
| `mux_amp_rabi` | `skip`: points omitted before fitting |
| `mux_len_rabi` | `decay`: fit the envelope; `fit_phase`: fit the phase offset |
| `mux_t1` | `dual_exp`: fit two components; `skip`: points omitted before fitting |
| `mux_t2ramsey` | `fit_fringe`: fit oscillations; `fit_phase`: fit their phase offset |
| `mux_t2echo` | `fit_method`: `fringe` or `decay`; `fit_phase`: fit the fringe phase offset |
| `mux_singleshot_ge` | `initial_state`: `ground` or `excited`; `backend`: `pca` or `center`; `logscale`, `align_t1`, `length_ratio` |

The three pulse-scan recipes also accept:

| Input | What to supply | If omitted |
| --- | --- | --- |
| `sweeps` | One `{start, stop}` for every original tone, including nonparticipants | Keep ranges |
| `n` | A positive integer point count shared by all tones | Keep Expts |

Frequency endpoints use MHz, amplitude endpoints gain in a.u. within [-1, 1] and length
endpoints µs. Each sweep accepts only start and stop; use top-level `n` for the
shared count. A list length mismatch returns `needs_parameters` naming missing
or extra original positions. Null `sweeps` clears every range's bounds; null
`n` clears the common count.

The recipe opens or resets the tab, sets experiment values, applies overrides
in order, then calls `check_ready()`. Duplicate override paths run in order;
the last value wins, including null. Readiness errors list every owner path and
reason. They prevent Run but do not roll back earlier edits. Readout identities
must be valid for all tones; only participant drive/sweep settings are required.
Inactive settings may stay blank.

Use path arrays with string field names and integer indexes into the complete tone list.
For Q1/Q2/Q3, `participants: [2, 0]` measures Q3 then Q1.
Q3 edits still start with `["tones", 2]`, not row 0 or the name `Q3`.
For example, set a common point count and override Q3's amplitude range:

```json
{
  "target": "MG3",
  "participants": [2, 0],
  "n": 51,
  "overrides": [
    {"path": ["tones", 2, "gain", "start"], "value": 0.0},
    {"path": ["tones", 2, "gain", "stop"], "value": 0.3}
  ]
}
```

These bounds illustrate the format, not approved device limits.
Use your entry's names and approved ranges. The Form chooses module sources;
a broken source reports an error rather than falling back to calibration.
There are no generic `library` or `inline` recipe inputs.

Use `select` with the exact option label or library key to change the source or waveform style.
Use `select: null` to clear a nullable selector. To edit a reference without choosing a new style,
copy it inline first. Each entry takes one operation. For example:

```json
[
  {"path": ["tones", 2, "drive"], "command": "to_inline"},
  {"path": ["tones", 2, "drive", "waveform"], "select": "Inline: cosine"},
  {"path": ["tones", 2, "drive", "waveform", "length"], "value": 0.1}
]
```

To preserve the current waveform family instead, use `"command": "to_inline"` at the waveform path
before setting its length. Already-inline fields accept the copy command without changing the draft.
The recipe applies overrides with `tab.apply_overrides` before `check_ready`. If an entry fails,
the error names its zero-based index and path. Earlier edits remain; later entries do not run.

[`draft_describe`](../../lib/zcu_tools/mcp/measure/operations.md#tab-cfg-協定) lists logical fields, options, and commands. Describe the tone list
and read `target.elements` for names and original indexes. Pulse-scan ranges use `start` and `stop`, with common count
`expts`. Delay-scan ranges retain their own common `start`, `stop` and `n`.
Set individual leaves when changing part of a range. Container replacement does
not merge with its previous value. An expression uses `{"expr": "..."}` and
stays an expression in the Form. Reps, rounds, recovery delay and the delay-scan
axis are shared, not per-qubit controls.

## Read conditions and results

This section covers qubit-drive reports. See the separate [OneTone](#mux_onetone) and [flux map](#mux-flux-maps) report descriptions for those recipes.
The report's `tones` list follows native analysis order. Each row carries its
original `index`, captured `name`, fit estimates or a `failure` reason.
For Q3/Q1, the first row has `index: 2`, not index 0. Use that original index
in override paths. GE reports Primary `tones` and Post `post_tones` separately.

`writeback_applied` is true only when a completed receipt confirms applied items.
A failed receipt ends the recipe with the owner diagnostic and triggers the Run's `save_on_exit()` cleanup.
It does not certify every fit or every saved format. `runs` identifies each tab,
adapter and acquisition, with its operation status, `stop_requested`, Save
receipts and cleanup errors. `stop_requested` records a stop request. Inspect
the actual result to assess data completeness. Full execution status also
exposes owner conditions, summaries and writeback candidates. Read the tab's
fixed capture to inspect unmeasured tones;
the authored report does not recreate a separate complete-list `actual` table.

Field edits retain their supplied provenance. Expressions are labeled derived;
literal overrides are explicit. Retained Form values are not evidence of a
completed calibration.

The combined `measurement` plot labels curves by original index and source name
in participants order. Individual `measurement_i` and analysis `fit_i` plots use
the original index `i`. Pulse scans show each qubit's actual scan coordinates.
Delay scans show the common requested delay. GE shows probe-off/on shot traces.

A failed fit reports its reason. When the owner exposes fit diagnostics, the
report row carries its primary `fit_quality` unchanged, or null when unavailable.
Ramsey rows also carry the owner's `sampling_quality` when available.
Nullable report estimates remain null when absent or nonfinite, never zero.
Full replies also contain the native analysis summary. Saved results keep the measured configuration and
names. Later Form edits, Reset or alias changes do not rewrite earlier reports.
Load Data changes the analysis source without changing current Form inputs.

## mux_twotone_spectrum

`mux_twotone_spectrum` opens `mux/twotone_spectrum`. It scans each participant's drive frequency and fits
its spectrum to estimate the qubit frequency and linewidth. Drives start
together at each scan point; mux readout waits for the longest drive.
Drive DAC frequencies advance in one shared hardware loop while mux readout
tones and ADC frequencies stay fixed.

Choose each tone's `drive` field. To set MHz bounds with overrides, use paths
such as `["tones", 2, "freq", "start"]` and `["tones", 2, "freq", "stop"]`,
or supply the full `sweeps` list.
Set shared `n` for all tones. The scans advance together by point number, not through every combination
of frequencies. Set `model_type` to `lor` or `sinc` to select the fit model.
The fitted curve is always shown.

Successful report rows contain `freq` and `fwhm` in MHz with their errors.
Inspect `measurement` and each `fit_i` for the peak and fit quality.
Check the fixed Run conditions for drive settings, sweep bounds, participants,
reps, rounds and recovery delay.

The recipe fits Primary, asks about Apply, then saves raw data and completed artifacts.
Candidates update each successful qubit's `freq` and `kappa` and add a frequency
sample at the captured bias. Review the destination, peak, linewidth and errors
using the [Save and Apply procedure](#save-review-and-apply).
[The frequency guide](../v2/mux/twotone_spectrum/guide.md) describes the GUI controls.

## mux_amp_rabi

`mux_amp_rabi` opens `mux/amp_rabi`. It scans drive gain on selected qubits and
fits Rabi oscillations to estimate pi and pi/2 gains.

Choose each `tones[i].drive`. Set `tones[i].gain.start` and `stop` in native
gain units, or supply the full `sweeps` list and one shared `n`.
Follow [Choose inputs](#choose-inputs) to edit a drive:
1. Read the logical fields, options, and commands at `tones.<i>.drive`.
2. In order, use `command: "to_inline"` to copy the drive, `select` to change the waveform choice, then `value` to set its fields.
3. Do not add the YAML `module` wrapper to logical paths.

Each scan point applies the corresponding
gain to all participants before mux readout.

Successful report rows contain `pi_gain` and `pi2_gain` with errors.
Inspect the oscillations in `measurement` and the fitted curves in `fit_i`.
Check drive settings and gain-sweep bounds in the fixed Run conditions.

The recipe fits Primary and asks about pulse updates. It saves raw data and completed artifacts after the decision.
Candidates copy the measured pulse into `<qubit>.pulses.pi_amp` and
`<qubit>.pulses.pi2_amp` with the fitted gains. Separate items update the x180/x90
module slots and `ext.pi_product`. For each qubit, a fitted gain above full
scale (1) omits its pulse and slot. `ext.pi_product` remains and notes a π gain
above full scale. Review pulse shape, gain and each destination before
[Apply](#save-review-and-apply).
[The amplitude Rabi guide](../v2/mux/amp_rabi/guide.md) covers individual GUI items.

## mux_len_rabi

`mux_len_rabi` opens `mux/len_rabi`. It scans drive duration and fits Rabi
oscillations to estimate pi and pi/2 lengths and the Rabi frequency.

Set `tones[i].drive` to a const or flat_top pulse. A flat_top duration must exceed
both ramps. Arb waveforms are not supported for this scan. Set each
`tones[i].length.start` and `stop` in µs, or supply the full `sweeps` list.
Set shared `n` for all tones.
The recipe does not stretch or crop a waveform to make it valid.

Successful report rows contain `pi_len` and `pi2_len` in µs and `rabi_f`
in MHz, with errors. Inspect `measurement` and `fit_i` for the oscillation
period and fit quality. Check drive settings and length-sweep bounds in the
fixed Run conditions.

The recipe fits Primary, asks about Apply, then saves raw data and completed artifacts.
Candidates include `ext.rabi_freq`, copied pi/pi2 pulses with fitted lengths,
x180/x90 module slots and `ext.pi_product`. Check the flat_top ramps and all pulse
and slot destinations in the [review step](#save-review-and-apply).
[The length Rabi guide](../v2/mux/len_rabi/guide.md) describes waveform restrictions.

## mux_t1

`mux_t1` opens `mux/t1`. It excites selected qubits, waits for a common delay,
and measures mux IQ to fit their energy relaxation.

Select calibrated pi pulses at `tones[i].drive`. Set the shared µs range with
overrides at `["delay", "start"]`, `["delay", "stop"]` and `["delay", "n"]`.
`sampling` defaults to `"linear"`; select `"decay"` for a nonuniform delay table.
There is one requested-delay axis for all participants.

Successful report rows contain `t1` and optional second decay `t1b` in µs
with errors. Compare the decay in `measurement` with each `fit_i`.
Check the shared delay range and pulse selections in the fixed Run conditions.

The recipe fits Primary and asks about T1 updates. It saves raw data and completed artifacts after the decision.
Candidates update the captured qubit's `t1` and add a T1 sample at captured bias.
Review the decay, error and destination before [Apply](#save-review-and-apply).
[The T1 guide](../v2/mux/t1/guide.md) describes the shared-delay measurement.

## mux_t2ramsey

`mux_t2ramsey` opens `mux/t2ramsey`. It applies x90, a common free-evolution delay
and a final x90, then fits decay or Ramsey fringes to estimate T2*.

For each tone, set **π/2 pulse** with `tones[i].drive` and **Applied phase-ramp detune** (MHz) with `tones[i].detune`. In `overrides`, use `["delay", "start"]` and `["delay", "stop"]` for **Delay › Start/Stop** (µs) and `["delay", "n"]` for **Delay › Expts** (count).

The report uses `t2` / `t2_err` for T2* and its standard error (µs), and `detune` / `detune_err` for Fitted fringe rate and its standard error (MHz). Analyze lists the source carrier and Applied detune separately from the fitted rate.

The recipe fits Primary, asks about Apply, then saves raw data and completed artifacts.
Candidates update `t2r` and its sample at captured bias. A frequency correction
requires a fringe fit, finite source carrier, finite actual detune and finite
fitted fringe rate. Its value is source carrier + actual detune - fitted fringe
rate. Unavailable actual detune omits that correction but can leave a usable T2*
result. Check the phase-wrap convention in the
[Ramsey guide](../v2/mux/t2ramsey/guide.md#next-step) before
accepting a correction. Follow the [review procedure](#save-review-and-apply).

## mux_t2echo

`mux_t2echo` opens `mux/t2echo`. It applies x90, half the requested delay, x180,
the other half-delay and a final x90. It fits the resulting decay or fringes to
estimate echo coherence.

For each tone, set **π/2 pulse** with `tones[i].drive`, **Pi pulse** with `tones[i].pi_pulse`, and **Applied phase-ramp detune** (MHz) with `tones[i].detune`. Use the same generator for the two pulses. In `overrides`, use `["delay", "start"]` and `["delay", "stop"]` for **Delay › Start/Stop** (µs) and `["delay", "n"]` for **Delay › Expts** (count).

The report uses `t2` / `t2_err` for T2 echo and its standard error (µs), and `detune` / `detune_err` for Fitted fringe rate and its standard error (MHz). The rate fields are zero for decay-only fits. Analyze lists the actual Applied detune separately.

The recipe fits Primary, then asks about `t2e` and a T2E sample at captured bias.
It saves raw data and completed artifacts after the decision. Echo does not propose a frequency correction.
Review those coherence results before [Apply](#save-review-and-apply).
[The Echo guide](../v2/mux/t2echo/guide.md) explains the two half-delays.

## mux_singleshot_ge

`mux_singleshot_ge` opens `mux/singleshot_ge`. It acquires paired probe-off/on
IQ shots for selected qubits. Primary fits their GE separation. Post uses that
Primary result to estimate a discrimination radius and confusion matrix.

Select each probe pulse at `tones[i].drive` and set `"shots"` to the number of
shots per preparation. An optional init pulse runs in both preparations.
The Form fixes reps and rounds at one. Shot pairing across tones remains intact.

Primary report rows contain `fidelity`, `theta`, `threshold` and `ge_s`.
They carry the joint histogram's `fit_quality` and the individual
`ground_fit_quality` and `excited_fit_quality`.
Post rows contain `ge_radius`. Inspect the probe-off/on traces in `measurement`,
Primary `fit_i` plots and Post `post_i` diagnostics. Check shot count and pulse
selections in the fixed Run conditions.

The recipe fits Primary and asks whether to apply its candidate before running Post.
It then fits Post, asks separately about that candidate and saves raw shots and completed artifacts.
You can skip Primary and still accept Post. The report lists confirmed writes in
`primary_writeback_applied` and `post_writeback_applied`.
Each stage proposes one complete readout module replacement. Primary updates
successful tones with center-only circle classifiers; Post includes radius and
the 3×3 confusion matrix. Failed tones keep their library classifier. One Apply
batch accepts Primary before Post. Separate Apply calls use the last complete
replacement; Primary after Post removes radius and matrix. Both proposals
replace the readout module's `metadata.fidelity` list. The fitted width `ge_s`
stays in the analysis result. This is not a four-state joint assignment
calibration.
Before each [Apply](#save-review-and-apply), review the [GE diagnostics](../v2/mux/singleshot_ge/guide.md#read-the-figures)
and check [how writeback orders the fidelity list](../v2/mux/singleshot_ge/guide.md#next-step).

## Save, review and Apply

After Run, each recipe analyzes Primary and asks for a writeback decision.
On acceptance it applies the selected captured items. GE then analyzes Post
and asks for a second decision. Leaving `save_on_exit()` synchronously saves the Run's
raw data and completed artifacts, including when analysis or review raises.
Inspect each output's save status and error in `runs`. Recipe completion alone does not
mean every requested output format saved successfully. Native `data.h5` is the
source for Load Data. Ramsey and Echo exports keep IQ on the delay/tone grid and
actual detune and source frequency on the tone-only grid in both native and
Labber files.

Use the adapter summary and figures to review each tone. Check each candidate's
proposed value and resolved path against that Run or Load's captured bindings.
Current aliases cannot replace missing historical bindings. Before Apply, check the currently active entry or point; the proposal does not pin [the write destination](../../lib/zcu_tools/gui/app/measure/writeback/README.md#apply).

Call `answer_and_wait` with the current `request_id`. To apply candidates, set
`answer.accepted` to true and include their IDs and any overrides in
`answer.selections`. To skip the stage, set `answer.accepted` to false and use
empty selections. A duplicate or unknown ID leaves the question pending, so
correct the selection and retry with the same request ID. The recipe applies
each stage's accepted selections.

`cancel(execution=..., scope="run")` requests that acquisition stop. When the Run
returns normally, the recipe can analyze and save the available data, which may
be partial. With no Run in progress it is a no-op.
`scope="recipe"` ends the script as cancelled, with a null report and Run history.
Cancellation during `await tab.run()` leaves acquired data in the tab. After the
recipe enters `save_on_exit()`, leaving that scope attempts one synchronous Save.
Check `runs[].save_errors` in the summary or `outcome.runs[].save_errors` in full
`status` for an exception from that Save.
A failed step reports its error without retrying acquisition. Inspect saved data
and artifact statuses before starting another run.
