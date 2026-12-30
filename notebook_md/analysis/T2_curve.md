---
jupyter:
  jupytext:
    cell_metadata_filter: tags,-all
    notebook_metadata_filter: language_info
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.4
  kernelspec:
    display_name: zcu-tools
    language: python
    name: python3
  language_info:
    codemirror_mode:
      name: ipython
      version: 3
    file_extension: .py
    mimetype: text/x-python
    name: python
    nbconvert_exporter: python
    pygments_lexer: ipython3
    version: 3.13.11
---

# T2 curve

**Readers:** operator, lab-author. Fit T2 echo samples with T1, flux-noise and photon-shot-noise contributions.

The notebook reads the files of one entry: the fit exported by the Fluxdep GUI,
the sample records and, when they exist, the fit exported by the Dispersive GUI
and the T1 fit saved by [T1 curve](T1_curve.md). Without a Dispersive fit it
leaves photon shot noise out. Without a T1 fit it draws 2·T1 from the samples.

Model:

`1/T2e = 1/(2*T1) + sqrt(ln 2) * A_phi * |domega01/dPhi| + n_th * kappa * chi^2/(kappa^2 + chi^2)`.

The fit always subtracts the measured T1, never the T1 model.

# Import

```python
%load_ext autoreload

import json
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display
from zcu_tools.analysis.flux import DevicePeriod, FluxFrame
from zcu_tools.resources.record_table import flux_from_frame

%autoreload 2
import zcu_tools.notebook.analysis.fit_tools as zfit
import zcu_tools.notebook.analysis.t1_curve as zt1
import zcu_tools.notebook.analysis.t2_curve as zt2
```

# Read the entry

`kappa` is the resonator linewidth κ/(2π). No file stores it, so type it here.

```python
entry = Path("../../result/Q12_2D7")
qubit = "Q4"
image_dir = entry / "analysis" / "t2_curve" / qubit
image_dir.mkdir(parents=True, exist_ok=True)

fluxdep = json.loads((entry / "analysis/predictors" / f"{qubit}.json").read_text())
assert fluxdep["version"] == 2, "unexpected file version; see migrations/README.md"
params = tuple(fluxdep["params"][name] for name in ("EJ", "EC", "EL"))  # GHz

resonator = None
path = entry / "analysis/dispersive" / f"{qubit}.json"
if path.exists():
    dispersive_file = json.loads(path.read_text())
    assert dispersive_file["version"] == 1, "unexpected file version; see migrations/README.md"
    dispersive = dispersive_file["params"]
    resonator = {"bare_rf": dispersive["bare_rf"], "g": dispersive["g"], "kappa": 14.8e-3}  # GHz

t1_fit = None
path = entry / "analysis/t1_curve" / f"{qubit}.json"
if path.exists():
    t1_file = json.loads(path.read_text())
    assert t1_file["version"] == 2, "unexpected file version; see migrations/README.md"
    t1_fit = t1_file["params"]

print("EJ, EC, EL =", params, "GHz")
print("resonator =", resonator)
print("T1 fit =", t1_fit)
```

# Samples and flux

Column names and units are listed in
[sample columns](../../lib/zcu_tools/resources/record_table/README.md#樣本欄名).
Rows recorded before the flux calibration have no flux and drop out of the window below.
To supply another flux source, assign your own `samples["flux"]`.

```python
samples = pd.read_json(entry / "samples" / f"{qubit}.jsonl", lines=True)
samples = samples.drop_duplicates("run_id", keep="last")

fallback_frame = None
# For rows without a calibration, choose one explicitly. Units must match the record:
# fallback_frame = FluxFrame(0.1, {"bias_device": DevicePeriod(8.2e-3, "A")})
samples["flux"] = flux_from_frame(samples, fallback_frame=fallback_frame)
print(len(samples), "rows,", int(samples["flux"].isna().sum()), "without flux")
```

# Optional f01 correction

Move each flux to where the model f01 matches the measured one. Rows without
`freq_mhz` keep their flux.

```python
apply_f01_correction = False

if apply_f01_correction:
    measured = samples["flux"].notna() & samples["freq_mhz"].notna()
    correction = zfit.correct_flux_from_f01(
        samples.loc[measured, "flux"].to_numpy(),
        1e-3 * samples.loc[measured, "freq_mhz"].to_numpy(),
        params,
        max_abs_flux_correction=0.03,
    )
    print("skipped", correction.skipped_count, "of", int(measured.sum()))
    samples.loc[measured, "flux"] = correction.corrected_fluxs
```

# Pair T1 with T2

A workflow writes T1 and T2 of one flux in one row, and every such row counts.
Single Runs write them in separate rows, so `pair_t1_t2` joins those whose flux
agrees to 1e-4 Φ0. Fluxes that differ by a whole period are equivalent;
shift each one into the window first.

```python
window = (0.49, 0.53)
max_relative_error = 0.5

samples["flux"], _, inside = zfit.align_flux_to_window(samples["flux"].to_numpy(), window)
pairs = zt2.pair_t1_t2(samples[inside])
t2 = pairs[
    (pairs["t2e_us"] < 2 * pairs["t1_us"])  # also drops a flux without T1 or T2
    & ~(pairs["t2e_err_us"] >= max_relative_error * pairs["t2e_us"])
]
print(len(t2), "of", int(pairs["t2e_us"].notna().sum()), "T2 rows selected")
display(pairs)

fig, ax = zt2.plot_t2(pairs)
# Add the bias of one device on top:
# frame = fluxdep["flux"]
# devices = {name: DevicePeriod(period, frame["unit"][name]) for name, period in frame["period"].items()}
# zfit.add_device_axis(ax, FluxFrame(frame["offset"], devices), device_name="bias_device")
fig.savefig(image_dir / "T2e_vs_flux.png")
```

# Probe flux noise

Flux noise alone explains every sample with its own `A_phi`. The median is a
start value for the fit. Pass `known={"n_th": 1e-3}` with `resonator=resonator`
to subtract a known photon number first.

```python
flux_probe = zt2.probe_t2(t2, params, "A_phi")
init = {"A_phi": flux_probe["A_phi"].median()}
print(f"A_phi = {init['A_phi']:.3e} Phi0/sqrt(Hz), at most {flux_probe['A_phi'].max():.3e}")

fig, _ = zt2.plot_t2_probe(flux_probe, "A_phi", init["A_phi"])
fig.savefig(image_dir / "Gamma_phi_vs_flux_sensitivity.png")
```

# Probe photon shot noise

Away from half flux, flux noise passes for photons. So start from the smallest
`n_th`, and compare it with the sample next to half flux.

```python
if resonator is not None:
    photon_probe = zt2.probe_t2(t2, params, "n_th", resonator=resonator)
    init["n_th"] = photon_probe["n_th"].min()
    half = t2.loc[(t2["flux"] - 0.5).abs().idxmin()]
    print(f"n_th = {init['n_th']:.3e}")

    fig, _ = zt2.plot_t2_probe_flux(photon_probe, "n_th", init["n_th"])
    fig.savefig(image_dir / "n_th_vs_flux.png")
    fig, _ = zt2.plot_t2_photon_limit(half, params, resonator)
    fig.savefig(image_dir / "T2e_thermal_photon_limit.png")
```

# Combined fit

`init` names the mechanisms to include; remove one with `init.pop("n_th")`.
A name in `at_bounds` means the result is the bound, not a fit.

```python
bounds = {"A_phi": (1e-8, 1e-4), "n_th": (1e-8, 1e-1)}
fit = zt2.fit_t2(
    t2,
    params,
    init,
    resonator=resonator,
    bounds={name: bounds[name] for name in init},
    # fixed=("n_th",),
    t1_errors=zt2.MeasurementErrorPolicy(nan_policy="bin_median", fallback_error=1.0),  # us
    t2_errors=zt2.MeasurementErrorPolicy(
        nan_policy="bin_median",
        absolute_floor=0.2,  # us
        relative_floor=0.05,
    ),
    weighting=zt2.FluxResidualWeighting(
        mode="equal_flux_bin", bin_width=0.002, origin=window[0]
    ),
    max_nfev=10000,
)
print(fit.message, "| reduced chi2 =", fit.reduced_chi2)
print("fixed =", fit.fixed, "| at bounds =", fit.at_bounds)
display(pd.DataFrame({"value": fit.values, "stderr": fit.stderr}))
display(fit.table)
```

# Identifiability

The matrix uses the natural logarithm of the free parameters.
The table lists parameters with |correlation| > 0.95 or σ(ln p) > 1 and why.
A standard error of `None` means the samples do not constrain the parameter.

```python
if fit.correlation is not None:
    fig, _ = zfit.plot_fit_correlation(fit.correlation)
    fig.savefig(image_dir / "T2_correlation.png", bbox_inches="tight")
display(zfit.make_weak_parameter_table(zfit.find_weak_parameters(fit.correlation)))
```

# Model curves

Each curve is the T2 that one mechanism alone would allow.

```python
grid = np.linspace(*window, 1000)
if t1_fit is not None:
    t1_line = zt1.t1_curves(params, t1_fit, grid, purcell=resonator)["t1_us"].to_numpy()
else:
    measured = t2.sort_values("flux")
    t1_line = np.interp(grid, measured["flux"], measured["t1_us"])
curves = zt2.t2_curves(params, fit.values, grid, t1_line, resonator=resonator)
fig, _ = zt2.plot_t2(t2, curves, text=zt1.parameter_text(fit.values))
fig.savefig(image_dir / "T2e_flux_noise_fit.png", bbox_inches="tight")
```
