# Offline migrations

**Readers:** operator, lab-author, framework-dev. Use this directory for one-time conversions. Runtime packages must not import it (ADR-0072). The next format change can add a converter here if data arrives late from another machine.

## Choose a migration

| Input | What to do |
| --- | --- |
| Native major 4 `data.h5` | Use the current experiment's Load. A missing typed cfg does not invalidate the measured data. |
| Native major 3 `data.h5` | [Convert it to major 4](#convert-native-major-3-to-major-4). |
| Archived `legacy.h5` | Leave the file in its Run directory. Use the [format history](../docs/storage-format-history/INDEX.md) to select a compatible offline reader. Renaming it back is not a conversion. |
| An old `params.json`, a version 1 T1 result, or workflow samples with nested values | [Convert the analysis files](#convert-old-analysis-files). |
| A result entry with `predictors/`, `dispersive/` or `records/components/` at the old place | [Move it to the current layout](#move-old-entries-to-the-current-layout) first. |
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

The converted file keeps the metadata, cfg, other documents, opaque groups and modification time. A file is replaced only if the current Result reads the new one. Rerun the same command after an interruption: converted files are skipped, and an unfinished `data.h5.v4` is replaced. Exit code 1 means that at least one file stayed major 3, and each is listed with its reason.

- Unit conversion can change the last digit of a coordinate.
- If a run has both a mean and `iq_moments`, the mean comes from the moments. Points without moments keep their stored mean.
- Index axes such as `Shot Index` must equal 0, 1, 2, … and become dimension names. A file with other values is refused.
- `twotone/reset/rabi_check` files with two branches get an unmeasured third branch filled with NaN.
- MIST, T1 tone sweep, Raman and STIRAP runs stored class numbers only. The converted counts have class names but no confusion matrix; the original classifier stays in cfg.
- Mean-only Gain Amp Rabi files are written as one shot per measured gain. The mean is unchanged and has no error bar. The document `/docs/native_v3_to_v4` says that the counts are placeholders. A file that also has `iq_moments` keeps those sums, and is refused if its mean disagrees with them.
- Mean-only `onetone/freq` files are refused, because a mean does not determine the shot counts that major 4 stores.
- Files above 2 GiB are refused unless `--max-bytes` allows them. Conversion needs several times the file size in memory.

## Move old entries to the current layout

[`migrations.entry_layout`](entry_layout.py) moves samples, analysis results and import reports to the folders in the [entry layout](../lib/zcu_tools/resources/entry/README.md#目錄結構). It never changes file contents. The [format history](../docs/storage-format-history/2026-12-31-entry-layout.md) lists the old and new places. Close programs that use the entries first, and update every computer that writes to them.

Preview first. This changes nothing:

```bash
uv run --directory . --no-sync -- python -m migrations.entry_layout /path/to/result/*/
```

Add `--backup /path/to/backup` to move the files. Each file is first copied to `<backup>/<entry>/` under its old path. The backup directory must be outside the entries. Every argument must be an entry. If one has no `parameters.yaml`, or two have the same name, the tool stops before the first move.

- A file whose destination exists stays where it is and is listed as `failed`. The others still move. Exit code 1 means that at least one file failed.
- Symbolic links are not moved. Each is listed as `failed`; move it by hand.
- A rerun continues after an interruption.
- `kept` lists top-level items that are not in the layout, for example `figures/`.
- Old folders that end up empty are removed.

## Convert old analysis files

The T1, T2, design and MIST notebooks read separate files in a result entry. [`migrations.analysis_files`](analysis_files.py) writes those files from an old `params.json`, and updates two older formats inside the entry. It handles one component per call. An entry with the old folders must be [moved](#move-old-entries-to-the-current-layout) first; the tool refuses it. Close programs that use the entry first.

| Input | Output |
| --- | --- |
| `params.json` given with `--params` | `<component>.json` in `analysis/predictors/`, `analysis/dispersive/` and `analysis/t1_curve/`. A file that exists is skipped. |
| `analysis/t1_curve/<component>.json` version 1 | The same file as version 2, with the fitted values, standard errors and fixed parameters only |
| `samples/<component>.jsonl` | Old workflow rows get the [column names of a single Run](../lib/zcu_tools/resources/record_table/README.md#樣本欄名). Other rows keep their bytes. |

Preview first. This changes nothing:

```bash
uv run --directory . --no-sync -- python -m migrations.analysis_files /path/to/result/Q12_2D7 --component Q4 \
  --params "/path/to/result/Q12_2D[7]/Q4/params.json" --device bias_device=A
```

Add `--backup /path/to/backup` to write. The backup directory must be outside the entry. Each replaced file is copied there first, and `params.json` itself is never changed. Omit `--params` to update only the files in the entry. A rerun changes nothing. Exit code 1 means that at least one item failed, and each is listed with its reason.

- `params.json` does not name the instrument or unit of its flux values. Pass them with `--device NAME=UNIT`. The name must match the instrument in the sample records.
- T1 values are copied as they are. Quality factors fitted with an early program version can be off by 2π, and the numbers alone do not show it. Read [ADR-0071](../docs/adr/0071-coherence-units.md) before you use them.
- Transition annotations and unknown sections are listed as `kept`. They stay only in `params.json`.
- A timestamp without a time zone becomes unknown.
- The design notebook used to write a `params.json` with design values. Do not convert that one.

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
