# Offline migrations

**Readers:** operator, lab-author, framework-dev. Use this directory for one-time conversions. Runtime packages must not import it (ADR-0072). The next format change can add a converter here if data arrives late from another machine.

## Choose a migration

| Input | What to do |
| --- | --- |
| Native `data.h5` | Use the current experiment's Load. A missing typed cfg does not invalidate the measured data. |
| Archived `legacy.h5` | Leave the file in its Run directory. Use the [format history](../docs/storage-format-history/INDEX.md) to select a compatible offline reader. Renaming it back is not a conversion. |
| Parameters, file names, predictors or component records | Use the [parameter upgrade guide](../docs/parameter-upgrades.md). Preview first. |
| Older imports and retired converters | See the [baseline change](../docs/storage-format-history/2026-12-30-migration-baseline.md). The commands below belong to Git revision `c8cde6520`, not this checkout. |

Use an isolated checkout and copies of the inputs. To inspect the original commands without changing branches:

```bash
git show c8cde6520:migrations/README.md
```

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
