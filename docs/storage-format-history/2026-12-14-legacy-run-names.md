# 舊匯入 run 目錄加上實驗名

> 本頁的 `migrations` 指令屬於歷史版本 `c8cde6520`，只在隔離 checkout 對資料副本執行。

**讀者：** operator、framework-dev、agent。辨識只含 run_id 的舊匯入目錄，預覽改名，並從舊路徑找回資料。

## 改了什麼

2026-10-19、10-20 的歷史匯入以 run_id 當目錄名。run_id 裡的時間是匯入時間，不是量測時間。改名後，從目錄名就看得出實驗種類：

```text
runs/20261019T100121Z-9ab245/data.h5
runs/twotone.flux_dep.freq_20261019T100121Z-9ab245/data.h5
```

工具用現行量測的 `default_save_stem` 組名。它把實驗名中的 `/` 換成 `.`，保留大小寫，不補 point 或角色，最後接上 `_<run_id>`。例如 `twotone/flux_dep/freq` 對應 `twotone.flux_dep.freq`。

## 如何辨識與對照舊路徑

候選是 `Database/<entry>/runs/` 的直接子目錄，名稱完全符合 `YYYYMMDDTHHMMSSZ-` 加六個小寫十六進位字元。目錄須只含 `data.h5`。檔案根 attr `producer` 須為 `zcu_tools offline historical import`，`groups/legacy` 的 attr `experiment` 須是非空文字，`run_id` 須等於舊目錄名。工具不讀取名稱已帶描述的目錄，例如 `historical-figures-*` 或新量測目錄。

從舊報告拿到 run_id 時，在同一個 `runs/` 找以 `_<run_id>` 結尾的目錄，再用 `data.h5` 裡的 `groups/legacy` attr `run_id` 核對。反過來，要找舊目錄名，保留新名稱最後一個 `_` 之後的 run_id 即可。若要查原始實驗名，讀檔內的 `experiment`。像 `overnight/t1_with_tone_0.025/e_populations` 原本就有 `.`，只看新目錄名分不出哪些點原本是斜線。

## 預覽與套用

一次處理一個 Database entry。先用第一行預覽，核對新舊名稱與總數，再加 `--apply`。執行時不要讓其他程式同時寫入該 entry 的 `runs/`。

```bash
uv run --directory . --no-sync -- python -m migrations.rename_legacy_runs "/path/to/Database/<entry>"
uv run --directory . --no-sync -- python -m migrations.rename_legacy_runs "/path/to/Database/<entry>" --apply
```

任一候選不合格或新名稱已存在時，工具列出問題並回傳 1，整批不改。若改名中途遇到 I/O 錯誤，工具回傳 2，列出已改與失敗的項目。排除錯誤後重跑相同命令，工具只處理剩下的舊目錄。

工具不重寫 `data.h5`，也不更新 `result/<entry>/records/` 中的 `historical-import.jsonl`、`migration-report.json` 或 `migration-state.json`。這些報告保留原路徑。改名後，不支援對這些 entry 重跑 `migrate_storage`。

[2026-10-27 的存檔命名條目](2026-10-27-labber-identity.md#遷移)所說的「不重命名舊輸出」只對這批目錄不再適用。其他舊輸出照舊不改名。
