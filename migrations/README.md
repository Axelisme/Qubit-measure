# Offline migrations

**Readers:** operator, lab-author, framework-dev. Use this directory for one-time conversions. Runtime packages must not import it (ADR-0072). The next format change can add a converter here if data arrives late from another machine.

## Choose a migration

| Input | What to do |
| --- | --- |
| Native major 4 `data.h5` | Use the current experiment's Load. A missing typed cfg does not invalidate the measured data. |
| Native major 3 `data.h5` | [Convert it to major 4](#convert-native-major-3-to-major-4). For a mean-only Amp Rabi run, [export a CSV](#amp-rabi-mean-only-csv-export). |
| Archived `legacy.h5` | Leave the file in its Run directory. Use the [format history](../docs/storage-format-history/INDEX.md) to select a compatible offline reader. Renaming it back is not a conversion. |
| Parameters, file names, predictors or component records | Use the [parameter upgrade guide](../docs/parameter-upgrades.md). Preview first. |
| Older imports and retired converters | See the [baseline change](../docs/storage-format-history/2026-12-30-migration-baseline.md). Those commands belong to Git revision `c8cde6520`, not this checkout. |

Use an isolated checkout and copies of the inputs. To inspect the original commands without changing branches:

```bash
git show c8cde6520:migrations/README.md
```

## Convert Native major 3 to major 4

GUI, Notebook and workflow Load accept only Native major 4. [`migrations.native_v3_to_v4`](native_v3_to_v4.py) converts every major 3 `data.h5` under a directory. Close programs that use those runs first.

Preview first. This converts and checks each file in a temporary directory and changes nothing under the root:

```bash
uv run --directory . --no-sync -- python -m migrations.native_v3_to_v4 /path/to/Database
```

To replace the files, name a backup directory outside the root. Each source is copied there under the same relative path before its replacement:

```bash
uv run --directory . --no-sync -- python -m migrations.native_v3_to_v4 /path/to/Database --backup /path/to/backup
```

The converted file keeps the metadata, cfg, other documents, opaque groups and modification time. A file is replaced only if the current Result reads the new one. Rerun the same command after an interruption: converted files are skipped. Exit code 1 means that at least one file stayed major 3, and each is listed with its reason.

- Unit conversion can change the last digit of a coordinate.
- If a run has both a mean and `iq_moments`, the mean comes from the moments. Points without moments keep their stored mean.
- Index axes such as `Shot Index` must equal 0, 1, 2, … and become dimension names. A file with other values is refused.
- `twotone/reset/rabi_check` files with two branches get an unmeasured third branch filled with NaN.
- MIST, T1 tone sweep, Raman and STIRAP runs stored class numbers only. The converted counts have class names but no confusion matrix; the original classifier stays in cfg.
- Mean-only Gain Amp Rabi and `onetone/freq` files are refused, because a mean does not determine the shot counts that major 4 stores.
- Files above 2 GiB are refused unless `--max-bytes` allows them. Conversion needs several times the file size in memory.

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
