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

# T1 curve with dynamic temperature

**Readers:** operator, lab-author. Fit T1 samples when the effective temperature is known at every frequency.

The steps are those of [T1 curve](T1_curve.md), which explains the model and
the figures. Only the temperature differs: each sample uses `Eff_T(f01)`, and
Purcell uses `Eff_T(bare_rf)`. The fit holds these temperatures.
The fit is not saved: a T1 result file holds one temperature, and
[T2 curve](T2_curve.md) reads the one that [T1 curve](T1_curve.md) saves.

# Import

```python
%load_ext autoreload

import json
from pathlib import Path

import matplotlib.pyplot as plt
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
image_dir = entry / "analysis" / "t1_curve_dynamicT" / qubit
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

# Temperature of every sample

The NPZ stores `fpts` in Hz and `T_effs` in K. Frequencies outside the curve
use its end value.

```python
with np.load("../../result/Eff_T/Eff_T_vs_Freq.npz") as raw:
    order = np.argsort(raw["fpts"])
    curve_ghz, curve_Temp = 1e-9 * raw["fpts"][order], raw["T_effs"][order]


def eff_T(f_ghz):
    outside = (np.asarray(f_ghz) < curve_ghz[0]) | (np.asarray(f_ghz) > curve_ghz[-1])
    if np.any(outside):
        print("warning:", np.count_nonzero(outside), "frequencies outside the Eff_T curve")
    return np.interp(f_ghz, curve_ghz, curve_Temp)


grid = np.linspace(*window, 250)
f01_mhz = pd.Series(zfit.predict_f01_mhz(params, t1["flux"].to_numpy()), t1.index)
if "freq_mhz" in t1:
    f01_mhz = t1["freq_mhz"].fillna(f01_mhz)  # the model fills in missing measurements
f01_ghz = 1e-3 * f01_mhz.to_numpy()
Temp = eff_T(f01_ghz)
grid_Temp = eff_T(1e-3 * zfit.predict_f01_mhz(params, grid))
if resonator is not None:
    resonator["Temp"] = float(eff_T(resonator["bare_rf"]))
    print(f"Purcell Temp = {resonator['Temp'] * 1e3:.2f} mK")

fig, ax = plt.subplots(constrained_layout=True, figsize=(7.5, 4.0))
ax.plot(curve_ghz, 1e3 * curve_Temp, color="black", label="Eff_T(f)")
ax.scatter(f01_ghz, 1e3 * Temp, facecolors="none", edgecolors="tab:red", label="samples")
ax.set_xlabel("f01 (GHz)")
ax.set_ylabel("Eff_T (mK)")
ax.grid()
ax.legend(fontsize="small")
fig.savefig(image_dir / "Eff_T_assignment.png", bbox_inches="tight")
```

# Probe one mechanism

Each mechanism alone explains every sample with its own Q. A flat Q against
frequency supports the mechanism. The shaded band is ±2σ of ln Q.
For the mean of the highest 10% of Q, use `table.Q.nlargest(int(np.ceil(0.1 * len(table)))).mean()`.
For a trend, fit the table yourself, for example `np.polyfit(np.log(table.omega), np.log(table.Q), 1)`.

```python
probes = {}
for noise, omega_range in {
    "Q_cap": (None, None),  # rad/ns
    "x_qp": (6.0, None),
    "Q_ind": (None, 4.0),
}.items():
    table = zt1.probe_t1(
        t1, params, noise, Temp=Temp, purcell=resonator, omega_range=omega_range
    )
    low, probes[noise], high = zt1.spread(table, noise)
    print(f"{noise} = {probes[noise]:.3e} ({low:.1e} to {high:.1e}) from {len(table)} rows")

    fig, _ = zt1.plot_probe(table, noise)
    fig.savefig(image_dir / f"{noise}_vs_omega.png")
    fig, _ = zt1.plot_probe_dipole(table, noise)
    fig.savefig(image_dir / f"T1s_vs_dipole_{noise}.png")

    lower, center, upper = (
        zt1.t1_curves(params, {noise: value, "Temp": grid_Temp}, grid, purcell=resonator)
        for value in (low, probes[noise], high)
    )
    fig, _ = zt1.plot_t1(
        t1,
        center,
        band=(lower, upper),
        text=zt1.parameter_text({noise: probes[noise]}) + "\nTemp = Eff_T(f01)",
    )
    fig.savefig(image_dir / f"T1s_fit_{noise}.png", bbox_inches="tight")
```

# Combined fit

```python
fit = zt1.fit_t1(
    t1,
    params,
    init={"Q_cap": 1e6, "x_qp": 1e-8, "Q_ind": 1e8, "Temp": Temp},
    bounds={"Q_cap": (1.0, 1e10), "x_qp": (1e-12, 1.0), "Q_ind": (1.0, 1e12)},
    purcell=resonator,
    errors=zt1.MeasurementErrorPolicy(
        nan_policy="bin_median",
        relative_floor=0.05,
        fallback_error=1000.0,  # ns
    ),
    weighting=zt1.FluxResidualWeighting(
        mode="equal_flux_bin", bin_width=0.01, origin=window[0]
    ),
    max_nfev=1000,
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
curves = zt1.t1_curves(params, {**fit.values, "Temp": grid_Temp}, grid, purcell=resonator)
fig, _ = zt1.plot_t1(t1, curves, text=zt1.parameter_text(fit.values) + "\nTemp = Eff_T(f01)")
fig.savefig(image_dir / "T1s_fit_eff.png", bbox_inches="tight")
```
