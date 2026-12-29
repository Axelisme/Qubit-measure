# Historical storage import

**Readers:** operator, framework-dev. Use this page to trace old imports. The importer was retired in the [migration baseline](storage-format-history/2026-12-30-migration-baseline.md). The current checkout does not supply a whole-tree import command.

## Preview the import

To reproduce an old import, inspect the original guide with `git show c8cde6520:docs/storage-migration.md`. Use that revision in an isolated checkout with copies of both source trees. Check pending items before applying anything.

## Back up before importing

At `c8cde6520`, the importer used `<checkout-name>-backup/` beside the checkout by default. `--backup-parent` selected its parent directory. See the backup section of `git show c8cde6520:docs/storage-migration.md`.

Keep the original backup, reports and source digests together. Historical paths in a report identify the files at import time. They are not instructions to overwrite a current Run. Never resume the importer or its source cleanup against a converted tree.

## Historical Native evidence

For the original evidence table, see the Native section of `git show c8cde6520:migrations/storage_migration/README.md`. Without a start time, both timestamps were `None` and completion was `unknown`. Without evidence of a point, the point was `None`. The importer preserved `singleshot/t1/t1_with_tone_sweep` and `twotone/ge/zigzag_scan` without assigning Native IDs because the shared tags did not identify the sweep axis.

The recorded Run ID, acquisition time, completion status and snapshot belong to the acquisition. Do not fill missing fields from filenames, filesystem timestamps or current settings. Preserve original cfg and import evidence even when a typed cfg cannot be restored.

## Source and destination paths

For the original source mapping, including samples and parameter archives, inspect `git show c8cde6520:migrations/storage_migration/README.md`. A pending item may have a later successful import. Check the entry, source digest and Run ID together.

## Processed spectrum mapping

The historical importer required evidence for axis order and units. Current spectrum readers do not infer missing evidence. See [Spectrum collections](storage-format-history/fluxdep-spectrums-v3.md).
