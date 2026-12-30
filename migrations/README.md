# Offline migrations

**Readers:** operator, lab-author, framework-dev. Use this directory for one-time conversions. Runtime packages must not import it (ADR-0072). The next format change can add a converter here if data arrives late from another machine.

## Choose a migration

| Input | What to do |
| --- | --- |
| Native major 4 `data.h5` | Use the current experiment's Load. A missing typed cfg does not invalidate the measured data. |
| Native major 3 `data.h5` | [Read it offline](#read-a-native-major-3-run). For a mean-only Amp Rabi run, [export a CSV](#amp-rabi-mean-only-csv-export). |
| Archived `legacy.h5` | Leave the file in its Run directory. Use the [format history](../docs/storage-format-history/INDEX.md) to select a compatible offline reader. Renaming it back is not a conversion. |
| Parameters, file names, predictors or component records | Use the [parameter upgrade guide](../docs/parameter-upgrades.md). Preview first. |
| Older imports and retired converters | See the [baseline change](../docs/storage-format-history/2026-12-30-migration-baseline.md). Those commands belong to Git revision `c8cde6520`, not this checkout. |

Use an isolated checkout and copies of the inputs. To inspect the original commands without changing branches:

```bash
git show c8cde6520:migrations/README.md
```

## Read a Native major 3 run

GUI, Notebook and workflow Load accept only Native major 4. To read a major 3 `data.h5`, pick the declaration for its experiment tag from [`NATIVE_3_SPECS`](native_specs.py). The tag is `experiment` in the file's `docs/metadata`. The source file is not changed.

```python
from pathlib import Path

from migrations.native import load_run
from migrations.native_specs import NATIVE_3_SPECS

specs = {spec.tag: spec for spec in NATIVE_3_SPECS}
record, snapshot = load_run(Path("/path/to/old/data.h5"), spec=specs["twotone/ge/t1"])
```

`record.result` is the current Result type in memory units, except that `twotone/ge/rabi_gain` keeps its historical mean and optional moments. If only the typed cfg is incompatible, `record.cfg` is `None` and `CfgUnavailableWarning` is emitted. A wrong tag, a missing variable or a wrong axis raises `ValueError`. This reader does not write a major 4 file.

A tag without a declaration, such as the `chain/` and `readout_tune_*` families, needs a historical checkout. Git revision `9c4a3a0c2` still loads major 3 in the GUI and Notebook.

## Amp Rabi mean-only CSV export

From the checkout root, pass one historical file and a new CSV path to [`migrations.amp_rabi_csv`](amp_rabi_csv.py):

```bash
uv run --directory . --no-sync -- python -m migrations.amp_rabi_csv /path/to/old/data.h5 /path/to/mean.csv
```

The exporter checks the Native major-3 header and the experiment tag `twotone/ge/rabi_gain`. It accepts only a `data` variable containing complex mean IQ in `a.u.` on a single unitless `Gain` axis. It does not reconstruct the run cfg. Files tagged `TimeDomain/amp_rabi` or containing shot moments are outside this export path.

The CSV has three columns, `gain`, `mean_i`, and `mean_q`, in the stored scan order. The tool leaves the source untouched and refuses an existing output path. It does not produce shot counts, second moments, SEM, or a replacement Native file.

## Legacy result/Database → Native storage

The historical `migrate_storage` importer and its mapping rules are documented in [Storage migration](../docs/storage-migration.md). Do not resume a historical manifest against a migrated tree.

## Ungroup library entries

Use the historical `upgrade_library` tool for a 2.x entry. The current library reader rejects a different major version.

## Module descriptions to metadata

The historical `migrate_module_desc` tool moved top-level descriptions into module metadata.

## Legacy Zigzag gain to Native

Inspect `git show c8cde6520:migrations/zigzag-gain.md` before using the historical gain converter. It cannot convert a length sweep.

## Reanalyze mean spectra offline

Use `migrations.onetone_mean.MEAN_SPEC` at `c8cde6520` for mean-only `onetone/freq` files with a `data` variable. A mean does not determine shot totals or second moments. The historical reader does not accept `signal` in place of `data`.

## Sample CSV → JSONL

Only the historical checkout supplies `plan_sample_csv` and `convert_sample_csv`. Do not append the same source again.
