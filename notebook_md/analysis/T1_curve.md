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
    display_name: Python 3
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

# T1 curve

**Readers:** operator, lab-author. Fit T1 samples with capacitive, quasiparticle, inductive and Purcell relaxation channels.

The notebook reads three files of one entry: the fit exported by the Fluxdep
GUI, the fit exported by the Dispersive GUI, and the sample records.
It ends by saving the T1 fit, which [T2 curve](T2_curve.md) reads back.

The model sums directional rates across the active mechanisms in a multilevel
rate matrix. It swaps Gibbs populations 0 and 1 to represent a π pulse
and selects the largest signed-amplitude decay mode of `1-p0(t)`.
Purcell adds a separate rate to this dominant lifetime.
Lifetimes of single mechanisms do not generally add as inverse lifetimes.

Pointwise Q probes invert the 0↔1 pair lifetime. Treat their estimates as
start values when Γ12/Γ10 is not small.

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
```

# Read the entry

`kappa` is the resonator linewidth κ/(2π). No file stores it, so type it here.

```python
entry = Path("../../result/Q12_2D7")
qubit = "Q4"
image_dir = entry / "analysis" / "t1_curve" / qubit
image_dir.mkdir(parents=True, exist_ok=True)

fluxdep = json.loads((entry / "analysis/predictors" / f"{qubit}.json").read_text())
dispersive_file = json.loads((entry / "analysis/dispersive" / f"{qubit}.json").read_text())
versions = (fluxdep["version"], dispersive_file["version"])
assert versions == (2, 1), "unexpected file version; see migrations/README.md"
dispersive = dispersive_file["params"]
params = tuple(fluxdep["params"][name] for name in ("EJ", "EC", "EL"))  # GHz
resonator = {"bare_rf": dispersive["bare_rf"], "g": dispersive["g"], "kappa": 14.8e-3}  # GHz
# resonator = None  # Leave Purcell out of the probes, the fit and the figures.

print("EJ, EC, EL =", params, "GHz")
print("resonator =", resonator)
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

# Fit window

Fluxes that differ by a whole period are equivalent, so shift each one into the window first.

```python
window = (0.48, 1.02)
max_relative_error = 0.25

samples["flux"], _, inside = zfit.align_flux_to_window(samples["flux"].to_numpy(), window)
t1 = samples[
    inside
    & (samples["t1_us"] > 0)
    & ~(samples.get("t1_err_us", np.nan) >= max_relative_error * samples["t1_us"])
]
print(len(t1), "of", int(samples["t1_us"].notna().sum()), "T1 rows selected")

fig, ax = zt1.plot_t1(t1)
# Add the bias of one device on top:
# frame = fluxdep["flux"]
# devices = {name: DevicePeriod(period, frame["unit"][name]) for name, period in frame["period"].items()}
# zfit.add_device_axis(ax, FluxFrame(frame["offset"], devices), device_name="bias_device")
fig.savefig(image_dir / "T1s.png")
```

# Temperature limit from Purcell

Above this temperature, Purcell alone would relax at least one sample faster than measured.

```python
Temp = 60e-3  # K
grid = np.linspace(*window, 1000)

Temp_upper = 150e-3
if resonator is not None:
    Temp_upper = zt1.purcell_Temp_limit(t1, params, resonator, Temp_range=(20e-3, Temp_upper))
print(f"Purcell Temp limit = {Temp_upper * 1e3:.2f} mK")
```

# Probe one mechanism

Each mechanism alone explains every sample with its own Q. A flat Q against
frequency supports the mechanism. The shaded band is ±2σ of ln Q.
To use the temperature that makes Q flattest, set
`probe_Temp = zt1.search_probe_Temp(t1, params, noise, (56.6e-3, Temp_upper), purcell=resonator)`.
For a trend, fit the table yourself, for example `np.polyfit(np.log(table.omega), np.log(table.Q), 1)`.

```python
probes = {}
for noise, omega_range in {
    "Q_cap": (None, None),  # rad/ns
    "x_qp": (6.0, None),
    "Q_ind": (None, 4.0),
}.items():
    probe_Temp = Temp
    table = zt1.probe_t1(
        t1, params, noise, Temp=probe_Temp, purcell=resonator, omega_range=omega_range
    )
    low, probes[noise], high = zt1.spread(table, noise)
    print(f"{noise} = {probes[noise]:.3e} ({low:.1e} to {high:.1e}) from {len(table)} rows")

    fig, _ = zt1.plot_probe(table, noise)
    fig.savefig(image_dir / f"{noise}_vs_omega.png")
    fig, _ = zt1.plot_probe_dipole(table, noise)
    fig.savefig(image_dir / f"T1s_vs_dipole_{noise}.png")

    lower, center, upper = (
        zt1.t1_curves(params, {noise: value, "Temp": probe_Temp}, grid, purcell=resonator)
        for value in (low, probes[noise], high)
    )
    fig, _ = zt1.plot_t1(
        t1,
        center,
        band=(lower, upper),
        text=zt1.parameter_text({noise: probes[noise], "Temp": probe_Temp}),
    )
    fig.savefig(image_dir / f"T1s_fit_{noise}.png", bbox_inches="tight")
```

# Combined fit

`init` names the mechanisms to include. Without `bounds`, each may move from
1/100 to 100 times its start value. A name in `at_bounds` means the result is
the bound, not a fit: widen it, or drop the mechanism.

```python
fit = zt1.fit_t1(
    t1,
    params,
    init={"Q_cap": probes["Q_cap"], "Q_ind": probes["Q_ind"], "Temp": Temp},
    bounds={"Temp": (56.6e-3, max(Temp_upper, Temp))},
    # fixed=("Temp",),
    purcell=resonator,
    errors=zt1.MeasurementErrorPolicy(
        nan_policy="bin_median",
        relative_floor=0.05,
        fallback_error=1000.0,  # ns
    ),
    weighting=zt1.FluxResidualWeighting(
        mode="equal_flux_bin", bin_width=0.01, origin=window[0]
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
    fig.savefig(image_dir / "T1_correlation.png", bbox_inches="tight")
display(zfit.make_weak_parameter_table(zfit.find_weak_parameters(fit.correlation)))
```

# Model curves

Orange circles mark where the second decay mode holds more than 10% of the
signal. A single measured T1 is ambiguous there.

```python
curves = zt1.t1_curves(params, fit.values, grid, purcell=resonator)
fig, _ = zt1.plot_t1(t1, curves, text=zt1.parameter_text(fit.values))
fig.savefig(image_dir / "T1s_fit_eff.png", bbox_inches="tight")
```

# Save the fit

```python
saved = {
    "format": "zcu.t1-curve",
    "version": 2,
    "params": fit.values,
    "stderr": fit.stderr,
    "fixed": fit.fixed,
}
path = entry / "analysis/t1_curve" / f"{qubit}.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(saved, indent=2))
```
