# `zcu_tools.plotting.fluxdep` — Fluxdep diagnostic figures

**讀者：** framework-dev。通量頻譜搜尋與選點診斷圖的 builder 契約。

`make_search_diagnostic_figure(result)` accepts the completed `DatabaseSearchResult`
from [`analysis.fluxdep.search`](../../analysis/fluxdep/README.md) and returns a
native Matplotlib `Figure` with an Agg canvas. It draws the observed and predicted frequencies,
plus per-parameter distance scatter (including lower bounds for pruned entries).
The figure uses constrained layout, so each draw re-fits it to the current canvas:
after a Qt resize the title and every subplot's axis labels stay clear of the
neighbouring subplots. It does not register with pyplot, present, or accept/save the result. Notebook and
GUI adapters choose when to show and retain it. GUI adopts the named figure into
its explicit Plots owner; Notebook publishes the ordinary figure with display.

`pick.make_flux_pick_figure(inputs, state, *, onetone=False)` returns a separate native Figure with
an Agg canvas for an accepted device-axis selection. It reuses `TwoLinePicker`
rendering without pyplot registration, display, widgets, or figure adoption;
`onetone=True` gives a OneTone spectrum the sample picker's background. The
caller owns naming, presentation and release. Numerical validation stays in the
shared analysis kernel. `pick.configure_flux_pick_axes(figure)` supplies the
coordinate-grid presentation shared by the fluxdep Qt preview and native output,
without changing analysis state or canvas ownership.

`onetone.OneTonePickPlot` projects captured OneTone inputs and committed peak
indices onto device/GHz and normalized-amplitude panels. The Qt OneTone view and
`make_onetone_pick_figure` share its layout and reusable artists. The builder
returns a separate Agg Figure; projecting onto a supplied GUI Figure does not
change its canvas. Neither path commits threshold or selection state.
Its background is `analysis.fluxdep.processing.onetone_background` (smoothed
magnitude subtracted from its maximum, with percentile colour limits), so
resonator dips draw dark under `gray_r`. The fluxdep GUI result preview, the
OneTone line picker and both OneTone PNGs (line pick and spectrum) call the same
function, so every OneTone view shares one background. It lives in analysis
because `TwoLinePicker` needs it and analysis cannot import plotting.

`twotone.TwoTonePickPlot` 把 `TwoTonePickView` 畫在原生 device／GHz 座標。
Qt、Notebook 與 `make_twotone_pick_figure` 共用畫法，接收 `TwoTonePickDisplay`。
`signal` 選擇來源 1 的 |z| 或來源 2 的 S。S 頻率兩端沒有數值的格子留白。
灰階預設下限是門檻減一半突出度，上限是門檻。低於下限全白，從下限的淺灰漸變至上限的黑色。
突出度不為正時，兩端都設為門檻，底圖只畫白與黑。門檻或突出度無法算出時，沿用等待結果時的 0–1 灰階範圍。`value_range` 可指定不同的上下限。
來源 1 用橙色，來源 2 用藍色，各可隱藏。`show_points=False` 暫時隱藏所有點與增減標記。
Show erased area 疊出已擦除的格子，關閉 Show origin 則讓選區外的底圖留白。
Show changes 畫點位增減與上一筆的掃掠範圍，`show_pointer` 畫尚未提交的筆刷範圍。
顯示更新保留原本的座標視窗。`make_twotone_pick_figure` 計算投影並回傳獨立的 Agg Figure，
可傳入 previous snapshot 顯示 Undo 的差異。兩種用法都不提交狀態或接管 Qt canvas。

`cross_selection.CrossSelectionPlot` shares calibrated flux/GHz rendering between
Qt and `make_cross_selection_figure`. Background cells follow sample centers,
including descending/nonuniform axes. Kept/dropped points, optional index-based
changes and the stroke's brush band use the captured joint bounds; drags and
the title behave as in the TwoTone renderer.
Native output owns a separate Agg canvas; rendering preserves the supplied canvas.

`spectrum.make_spectrum_figure` renders a published raw spectrum in native
device/GHz axes, with optional committed half/integer lines and sampled points.
`onetone` selects the OneTone dip-depth background; TwoTone draws `|signals|`.
It returns an independent Agg Figure without opening an interactive session.
The GUI RPC owner captures the published data and encodes the PNG; MCP decides
when to request this evidence.

`brush.BrushBand` draws the region a normalized-radius brush covers along a
stroke: one compound path of the circle at every vertex and the strip between
consecutive vertices, filled once under the nonzero rule. It follows the
circle-per-sample geometry of `analysis.fluxdep.stroke`, so the band shows what
the stroke will select or erase.

`palette` holds the shared point colours for fluxdep Qt pickers and
previews as well as notebook and MCP PNGs. TwoTone sources use orange and blue
from the detector panel. Selection feedback uses Okabe–Ito colours: Kept/Current orange, Added
blue hollow circles, Removed reddish-purple crosses, Dropped grey and the brush
sky blue. `transition_color(i)` cycles the eight Okabe–Ito colours for the fit's
compiled transitions, so Show's model lines and attributed points match. Half/integer flux lines use `HALF_FLUX_COLOR`/`INTEGER_FLUX_COLOR`
from `analysis.fluxdep.line_picker`, the line picker's own red and blue, in
pickers, previews and the spectrum PNG.

OneTone and TwoTone share this package's private sample-centered background
renderer. It keeps descending and nonuniform coordinates with their signal data;
it does not depend on lab live tools or a standalone liveplot backend.

This package does not own Qt canvas attachment, backend selection, interactive
`TwoLinePicker` gestures, or analysis state. Importing the root `plotting` package
does not load this renderer.
