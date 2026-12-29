# Sync LabData across computers

**Readers:** operator, agent. Set up LabData and use the same files on multiple computers.

## Reuse or change saved roots

Run `sync_data.py status` to see the saved local root, cloud root, and prefix. You do not need to run `setup` before each sync.

When both roots are saved, LabData is still usable, and `rclone.conf` exists, `setup` shows the saved roots. Press Enter to keep them without opening a browser or contacting the cloud. Next, enter a prefix to create the checkout's data links and set its default transfer scope. Press Enter to keep the current prefix, or to skip if there is none.

Enter `change` to choose different roots in the Web GUI. `setup` also opens the GUI on first use, when you supply `--labdata`, or when the existing settings are unusable. If you keep a prefix, the checkout's data links must point to that prefix under the new local root before `setup` saves the roots.

## First setup

From the repo root, create a local LabData directory and run:

```bash
mkdir -p ../QubitData
uv run --directory . --no-sync -- python scripts/sync_data.py setup --labdata ../QubitData
```

1. `setup` checks that the local root exists and does not overlap the checkout's protected paths. On first use it downloads and verifies the pinned rclone, then opens the official Web GUI. `setup --no-browser` prints the URL instead. The URL includes local login credentials. Do not share it.
2. In **Remotes → Add New Remote**, choose a cloud service and authorize it. You can also reuse an existing rclone remote. To use `bisync`, configure a personal Google Drive remote with your [own OAuth client](https://rclone.org/drive/#making-your-own-client-id), then authorize it with write access. For download-only use with `copy pull` or `sync pull`, you can use `drive.readonly`.
3. In **Explorer**, open the folder you want to use as the cloud data root, such as `lab-drive:QubitData`, and click **Refresh**. Check the path in the terminal and press Enter to confirm.
4. If you did not pass `--labdata`, enter an existing local directory. The default uses the cloud folder's name under your home directory, or the remote name if you selected the whole remote. Relative paths start at the working directory. If a terminal cannot decode your input, `setup` keeps the cloud selection and asks for the local path again. With redirected input or output, it exits instead.
5. Check both roots and confirm. Enter a checkout prefix such as `alice/pc1/sim` to create or verify the `result/` and `Database/` links before saving settings. Leave the prefix blank on first setup to save just the roots. `setup` does not transfer data. You can press Ctrl+C before link creation and saving start. rclone keeps account changes you made in the GUI.

![Google Drive connection form](images/data-sync/drive-form.jpg)

LabData can be a separate directory inside or outside the checkout. Do not use the checkout itself, an ancestor of the checkout, or the checkout's `result/`, `Database/`, `.data-sync/`, or anything under those paths. Keep the account file, tool cache, and bisync state directory outside LabData.

The checkout stores the roots in `.data-sync/sync.json` and one default prefix in `.data-sync/prefix`. Git does not track either file. With reusable roots, `setup --prefix alice/pc1/sim` works like `link alice/pc1/sim`: it sets the links and default prefix without opening the GUI or changing the roots.

If the tool cannot load an old root setting, run `setup` again. You do not need to move data or rebuild links that already point to the right place. All checkouts share the user-level `rclone.conf`. It contains credentials. Do not commit or share it.

`status --json` reads the saved prefix without inspecting the checkout links or contacting the cloud. `prefix` is `null` if there is no saved prefix. `configured` is true when the checkout has saved roots and the user has a local `rclone.conf`. `status` returns 0 in that case, even without a prefix.

## Choose a scope

`copy`, `sync`, and `bisync` use `.data-sync/prefix` when you omit the path. If there is no default, the command reports an error. Use `--all` for both entire roots. The commands do not require checkout links or check for `result/` or `Database/` inside the scope.

An explicit path selects the same subdirectory under each root. For example, `copy pull alice/pc1/sim` copies from `lab-drive:QubitData/alice/pc1/sim` to `../QubitData/alice/pc1/sim`. An explicit path and `--all` are mutually exclusive.

Separate path components with `/`. Empty components, `.`, `..`, and backslashes are not allowed. The local path cannot pass through a symlink or junction. All three commands exclude `.data-sync`, `*.lock`, and their contents regardless of case. You cannot select these paths through an alias such as a Windows short name. Ordinary backup folders still count as data. To keep `alice/pc1/sim-backup/` out of a transfer, select `alice/pc1/sim` or put the backup outside LabData.

## Copy and mirror in one direction

| Command | Effect |
|---|---|
| `copy push [prefix]` | Copy local files to the cloud. Keep files present only in the cloud. |
| `copy pull [prefix]` | Copy cloud files to LabData. Keep files present only in LabData. |
| `sync push [prefix]` | Mirror LabData in the cloud. Delete non-excluded files present only in the cloud. |
| `sync pull [prefix]` | Mirror the cloud in LabData. Delete non-excluded files present only in LabData. |

`copy` can overwrite a file of the same name. Both commands leave file comparison and exit codes to rclone. Neither follows or copies local links, creates empty source directories, or merges file contents. The local LabData root must exist. rclone handles missing scopes and can create a missing destination.

```bash
uv run --directory . --no-sync -- python scripts/sync_data.py copy push --all --dry-run
uv run --directory . --no-sync -- python scripts/sync_data.py copy pull alice/pc1/sim
uv run --directory . --no-sync -- python scripts/sync_data.py sync push alice/pc1/sim --dry-run
```

`copy` and `sync` show rclone progress, including during `--dry-run`. Use `--interactive` on a live run to use rclone's prompts. Otherwise neither command asks before making changes.

Both commands default to `--fast-list`. On remotes such as Google Drive, rclone can batch directory listing requests at the cost of more memory. If the preview on a shared drive misses recent uploads or shows unexpected deletions, wait and preview again. You can also set `RCLONE_FAST_LIST=false` and compare the preview. In Windows CMD use `set "RCLONE_FAST_LIST=false"`.

`sync` defaults to rclone's `--track-renames`. On a backend that supports it, rclone uses file hashes to find renames and move matched files without retransferring them. Set `RCLONE_TRACK_RENAMES=false` to turn it off. This setting does not control two-way renames.

## Sync in both directions

Set up the same cloud root on each computer. `bisync` requires a personal Google Drive remote with its own OAuth client ID, client secret, and refresh token. It does not support shared drives. Remove any `encoding` setting from that remote and unset `RCLONE_DRIVE_ENCODING` and `RCLONE_LOCAL_ENCODING`. The tool uses the pinned rclone's default name encoding on both sides. Like rclone, `bisync` follows folder shortcuts when resolving the configured cloud root. Below that root, an explicit path must resolve through real folders. A Drive folder with a same-name sibling of any kind makes the path ambiguous. On a case-insensitive local filesystem, siblings that differ only in case also make the path ambiguous. `bisync` names the ambiguous component and stops before applying changes.

```bash
uv run --directory . --no-sync -- python scripts/sync_data.py bisync alice/pc1/sim --dry-run
uv run --directory . --no-sync -- python scripts/sync_data.py bisync alice/pc1/sim
```

On the first run, `bisync` copies files present on only one side to the other. It records matching files and reports conflicts when both sides have different content at the same path. During this first comparison, matching size and modification time count as a match without a checksum. There is no initialization flag. If one side held an old copy that the other side deleted before the first run, `bisync` copies it back.

Each computer keeps its own record of the last synchronized paths, local inodes, and Drive IDs. All scopes for the same pair of roots share that record. If you switch from a subdirectory to `--all`, the old baseline still applies where it exists. Paths with no baseline follow the first-run rules above, so preview the wider scope before applying it. `bisync` uses local inodes and Drive IDs to recognize renames. On the local side, a file at a new path also has to match its last synchronized content to count as a rename. A directory rename changes the same directory on the other side without copying its unchanged files. rclone transfers new and changed files and preserves their modification times.

Before moving an item across the selected path boundary, use a scope that includes both locations, or use `--all` if both are under the configured roots. A narrower run cannot match the old and new paths. It can plan a deletion when an item leaves the scope, or treat an item entering the scope as new.

`bisync` uses the Google Drive Changes API to update an index of the entire cloud root, even when you sync just one path. Changes outside the selected path stay in the index for later runs. The first run lists the entire cloud root. It lists it again if the index or page token is missing, Drive rejects the token, or the last full listing was more than 24 hours ago. When a folder enters the cloud root or returns from Trash, `bisync` lists that folder to find its contents. Drive can take time to report a change. Each computer records its own sync writes immediately. If a change from Drive or another computer does not appear yet, run `bisync` again later.

By default, `bisync` summarizes planned actions and known transfer sizes. Add `--verbose` to list each planned action before applying it. The last path in that list is not the current transfer. Conflicts and skipped items always appear individually.

Each transfer batch starts with its direction. When both stdout and stderr are terminals, rclone refreshes progress every second. If either stream is redirected, rclone logs statistics at `NOTICE` level every 10 seconds and at the end of each batch. By default these go to stderr. A stricter log level such as `RCLONE_LOG_LEVEL=ERROR` hides them. The final `Summary` covers the whole plan.

Preview before applying changes. `--dry-run` lists moves, uploads, downloads, deletions, conflicts, and skipped items. It takes the bisync lock but does not modify either data tree, the index, or the sync record. A conflict leaves the item unchanged while unrelated work proceeds. To resolve a conflict, make the copies agree and run `bisync` again on the same scope to record the resolution. Preview that scope once more. Check that it reports no moves, creates, uploads, downloads, timestamp changes, deletions, or conflicts. Review any skipped paths separately. Exit `0` alone does not mean the plan is empty. Within the sync tree, the tool skips local links, Google documents and shortcuts, and names that cannot be represented safely on both sides. It also skips names that differ only in case when the local filesystem ignores case or the read-only case probe cannot tell.

Before deleting, `bisync` prints a count for each side and up to 20 paths. Enter `y` to delete. Enter `n` or press Enter to keep all planned deletions for the next run. Without a terminal, `bisync` declines deletions. Use `--force` to apply planned deletions without asking. Renames alone do not trigger a prompt. If you rename a local file and change its contents between syncs, `bisync` uploads the file under the new name and asks whether to delete the old one. Drive deletions go to Trash, where Drive normally keeps them for 30 days. Local deletions do not go to a trash folder. If a folder marked for deletion still contains excluded items, `bisync` reports a conflict and leaves the entire subtree and its sync record unchanged, even with `--force`.

| Exit | Meaning |
|---|---|
| `0` | Completed, or preview found no conflicts. |
| `1` | Another bisync holds the lock, the sync record cannot be read, or a local, Drive, or transfer error occurred. Read the error before retrying. |
| `2` | Run `setup` first. |
| `3` | Conflicts or declined deletions remain. Other planned work completed on a live run. |

If a run stops midway, rerun the same command. `bisync` compares the current files with its saved state and does not need a recovery flag. Finish measuring and saving before handing off to another computer. Do not edit the same files from both computers at once.

### Sync state and lock

Each pair of roots has one SQLite database in the state directory. It stores the sync record, cloud index, and page token. Clearing the rclone cache does not remove this database.

| Platform | Default state directory |
|---|---|
| Linux | `$XDG_STATE_HOME/qubit-measure/result-transfer/bisync-state/`, or `~/.local/state/qubit-measure/result-transfer/bisync-state/` if `XDG_STATE_HOME` is unset. |
| macOS | `~/Library/Application Support/qubit-measure/result-transfer/bisync-state/` |
| Windows | `%LOCALAPPDATA%\qubit-measure\result-transfer\bisync-state\` |

Use `bisync --state-dir DIR` to put the database and lock elsewhere. Choose a directory outside LabData and the rclone cache. If bisync cannot read the database, it reports the full path and stops before modifying either data tree. Delete that database only if you intend to start over with first-run adoption. Files previously deleted on one side can be copied back from the other.

Every bisync run holds `bisync.lock` in its state directory, even during a preview. Runs that share the directory cannot overlap, even when they use different checkouts, paths, or roots. Runs with different state directories have separate locks. Those locks do not make it safe for multiple runs to write to the same LabData at the same time. The lock does not affect `copy` or `sync`.

A blocked run reports the full lock path, the holder's PID, and its start time. Wait for the holder to finish or stop it before retrying. The operating system releases the lock on exit, even after a crash or force quit.

**Do not delete `bisync.lock` to clear a busy lock.** On Linux and macOS, deleting it can let a second run start while the first is still writing. A lock file left behind after exit does not block a retry.

Old rclone bisync history remains under `<cache-dir>/.data-sync/runtime/bisync/`, including its old pair-specific filter files. The new command does not read or remove it. You can delete that old directory by hand.

The default cache ends in `qubit-measure/result-transfer/`. On Linux it is under `$XDG_CACHE_HOME` or `~/.cache`, on macOS under `~/Library/Caches`, and on Windows under `%LOCALAPPDATA%/Cache`.

<a id="連結-checkout-與開啟其他來源"></a>

## Link a checkout or open another source

Run `link` to point the checkout's `result/` and `Database/` at the selected LabData prefix and save it as the default transfer scope:

```bash
uv run --directory . --no-sync -- python scripts/sync_data.py link alice/pc1/sim
uv run --directory . --no-sync -- python scripts/sync_data.py status --json
```

`link` and `setup --prefix` use NTFS junctions on Windows and directory symlinks on Linux and macOS. They keep correct links. If the checkout holds physical files or directories, broken links, or links to a different target, the command lists the expected targets and conflicts. It does not overwrite data or save the prefix. If the second link fails, check what remains before you retry. `link` does not change either root or the sync record.

To move old checkout data, back it up and close the GUI and other tools that use it. Move physical `result/` and `Database/` directories only after checking the LabData prefix for name collisions. If either checkout path is a broken or wrong link, inspect where it points and remove or rename only the link itself. Do not follow it and delete the target or its contents. Leave correct links in place. Then run `link`. Neither `setup` nor `link` moves old data.

If the command failed while saving the prefix, both links may already point to the intended targets. Inspect both links and use `status --json` to check the saved `prefix`; `status` does not inspect the links. When the saved roots are correct, fix the reported settings error and rerun `link` with the same prefix. It reuses the correct links. If `setup` did not save the intended roots either, retry `setup` instead.

Measure's [Results Browser](adr/0092-experiment-figure-presentation.md#results-browser-唯讀檢視) follows the checkout's `Database` link without `--project-root`. It does not use the `result` link. If the `Database` link changes or becomes a regular file after indexing, the old index refuses to read files or open analysis tabs. Restart Measure GUI when it says "Restart Measure GUI". Closing and reopening Results Browser does not rebuild its index. If it reports an invalid `Database` link, make sure the target is a readable directory before you restart.

Use `sources` to list cloud prefixes that directly contain `result/` or `Database/`. After download, give Measure the physical prefix directory on the reviewing computer as `--project-root`. Do not pass LabData itself or the `Database/` directory:

```bash
uv run --directory . --no-sync -- python -m apps.measure \
  --project-root "$HOME/QubitData/alice/pc1/sim"
```

Fluxdep and Dispersive read and write at the paths you choose. To update global parameters, select the downloaded entry directory and a qubit in the Export area. Fluxdep's default search database is under the checkout's `Database/simulation`. When Measure MCP opens a new GUI, set `project_root`. Attaching to an existing GUI does not change its root. Save writes to the local copy. The next upload or bisync that covers this prefix can send those changes back to the cloud.

See the [data sync module README](../lib/zcu_tools/utils/data_sync/README.md) for the pinned rclone release and setup service. For the local cache path, see [Sync state and lock](#sync-state-and-lock).
