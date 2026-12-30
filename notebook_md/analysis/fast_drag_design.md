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
---

**Readers:** operator, lab-author. Design a FAST-DRAG starting waveform, inspect the three plots, and save a formula asset and an editable design file.

This example runs offline on four example frequencies. It does not run an FTF simulation, connect to hardware, or read or change a pulse.

## Build the avoid list

Set the duration in ns and the carrier in MHz. Use 1–7 harmonics. Each row gives the center in MHz, the half-width in MHz, a dimensionless relative weight, and the photon count. Replace these rows with your own frequencies and weights, for example from a spectrum fit. Include strong one-photon transitions even when far from the carrier. If the photon count is unknown, add one row for each count. With a carrier of zero, enter signed offsets instead of absolute frequencies.

```python
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
from zcu_tools.analysis.fast_drag import (
    AvoidLine,
    DesignRequest,
    design,
    render,
)
from zcu_tools.resources.fast_drag_design_file import (
    FastDragAvoidLine,
    FastDragDesignFile,
    FastDragDesignSource,
    default_fast_drag_name,
    load_fast_drag_design_file,
    save_fast_drag_design_file,
    unique_fast_drag_name,
)
from zcu_tools.resources.waveform_assets import (
    ArbWaveformDatabase,
    fast_drag_formula_recipe,
    register_fast_drag_asset,
)

rows = [
    (4777.1, 3.0, 0.459, 2),
    (4756.7, 3.0, 0.584, 2),
    (4832.0, 3.0, 29.197, 1),
    (4900.8, 3.0, 16.713, 1),
]
request = DesignRequest(
    duration_ns=80.128205,
    carrier_mhz=4772.093205,
    n_harmonics=3,
    avoid=tuple(
        AvoidLine(freq, width, weight, photons) for freq, width, weight, photons in rows
    ),
)
```

## Design and inspect the plots

The solver returns I weights and β. It constrains the power of each listed one-photon window to at least 0.2 dB below the equal-I-area cosine at the design carrier. The score compares shapes; it does not estimate leakage. If the solver warns that energy may have moved outside the list, check for missing strong one-photon lines before using the design.

```python
result = design(request)
print("I weights:", result.shape.i_weights)
print("Beta (ns):", result.shape.beta_ns)
print("Weighted spectral score:", result.score)
if result.warning is not None:
    print(result.warning)
```

The first plot shows peak-normalized I, Q, and |I+iQ|. The next two show the envelope and its square on the RF axis. Each spectrum uses its own carrier power as 0 dBc. The dashed curve is the same-length cosine, relative to its own carrier power. Each shaded window is annotated on the spectrum for its photon count.

```python
_, waveform_ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
_, envelope_ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
_, squared_envelope_ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
render(
    request,
    result.shape,
    waveform_ax=waveform_ax,
    envelope_ax=envelope_ax,
    squared_envelope_ax=squared_envelope_ax,
)
plt.show()
```

## Register the formula asset

The example writes under `fast_drag_demo/` in the kernel's working directory. To register in Measure, set `waveforms_dir` to the entry's Database `arb_waveforms` directory and `designs_dir` to its Result `analysis/fast_drag_designs` directory before running the write cells. Use a writable entry. The example does not create a Measure entry.

The same builder as in Measure creates an editable formula from the I weights, β, and duration. The asset stores the formula and its peak-normalized I/Q samples, rendered at 10,000 samples per µs. If a key is already in use or another writer takes it before registration, the example uses the next free suffix, starting with `_2`. It never overwrites an asset.

```python
waveforms_dir = Path("fast_drag_demo/Database/example/arb_waveforms")
designs_dir = Path("fast_drag_demo/result/example/analysis/fast_drag_designs")
base_name = default_fast_drag_name(request.duration_ns, request.carrier_mhz)

waveforms = ArbWaveformDatabase(waveforms_dir)
recipe = fast_drag_formula_recipe(
    duration_ns=request.duration_ns,
    i_weights=result.shape.i_weights,
    beta_ns=result.shape.beta_ns,
)
asset_key = register_fast_drag_asset(
    base_name,
    waveforms.list(),
    create=lambda key: waveforms.create_from_formula(key, recipe, overwrite=False),
)
print("Registered formula asset:", waveforms.path_for(asset_key))
```

## Save and load the design

The JSON keeps the inputs, I weights, and β. The GUI can load it without running the solver again. The JSON is not a playable asset. Existing design files and assets are named independently; neither write replaces an existing file.

```python
design_file = FastDragDesignFile(
    duration_ns=request.duration_ns,
    design_carrier_mhz=request.carrier_mhz,
    avoid=tuple(
        FastDragAvoidLine(
            freq_mhz=line.freq_mhz,
            half_width_mhz=line.half_width_mhz,
            weight=line.weight,
            photons=line.photons,
        )
        for line in request.avoid
    ),
    i_weights=result.shape.i_weights,
    beta_ns=result.shape.beta_ns,
    source=FastDragDesignSource(created_at=datetime.now(UTC).isoformat()),
)
design_name = unique_fast_drag_name(
    base_name, {path.stem for path in designs_dir.glob("*.json")}
)
design_path = designs_dir / f"{design_name}.json"
save_fast_drag_design_file(design_path, design_file)
loaded = load_fast_drag_design_file(design_path)
print("Loaded design:", design_path.resolve())
print("Restored I weights and beta (ns):", loaded.i_weights, loaded.beta_ns)
```

For a CZ run, select the registered waveform on the pulse yourself, then recalibrate gain and carrier. Treat the computed shape as a draft and calibrate β experimentally. Redesign if calibration moves the carrier by more than 0.1 MHz.
