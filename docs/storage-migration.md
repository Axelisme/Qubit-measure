# 舊資料遷移 CLI 指南

**讀者：** operator、agent。使用離線 CLI 將一個舊 qubit 的 result／Database 遷移到新 entry，核對報告並處理重跑。

本指南處理 `result/<chip>/<qubit>/` 與 `Database/<chip>/<qubit>/`。查各格式的轉換目的與報告的 `preserved`／pending 判定，見[遷移規格〈來源檔案與目的〉](../migrations/storage_migration/README.md#來源檔案與目的)。不要把 `preserved` 當成現有分析工具可以開啟的保證。

先依 [資料狀態對照表](../migrations/README.md) 選入口。Native 舊 component 不再走本工具，使用 [flux v1→v2→v3 升級](flux-migration.md)。Record 的舊值歸屬使用同一長期 CLI 的 [record 範圍](record-device-upgrades.md)。

核對 flux 診斷時，見 [Flux 升級指南〈Storage 匯入的來源與覆寫〉](flux-migration.md#storage-匯入的來源與覆寫)，確認 `flux_dev` 來源、offset 重算與 point 覆寫。缺名儀器依報告定位，再按[具名 flux 的裝置改名步驟](record-device-upgrades.md#改名與改接線)處理。捨棄的 coil half／int 也列在報告中。

內部欄位對照與 publication 契約見 [storage migration 規格](../migrations/storage_migration/README.md)。獨立 CSV converter 的 API 與 CLI 見 [migrations README](../migrations/README.md#sample-csv--jsonl)。

## 目錄

- [確認路徑與授權](#確認路徑與授權)
- [先執行 dry-run](#先執行-dry-run)
- [正式執行與備份](#正式執行與備份)
- [核對結果與 pending](#核對結果與-pending)
- [中斷與完成後重跑](#中斷與完成後重跑)
- [差異與 exit status](#差異與-exit-status)
- [來源清理與後續使用](#來源清理與後續使用)

## 確認路徑與授權

停止會寫入來源與目的的 GUI、Notebook、agent 及其他 writer。工具不提供多程序 writer 協調或掉電交易保證。它只操作離線檔案，不操作硬體。

正式執行前，向使用者確認本次讀寫範圍，以及完成後刪除兩棵舊來源的授權。未取得刪除授權時，只執行 dry-run。逐項確認：

- `--repo-root` 是本次受保護的 checkout，所有路徑都使用已確認的絕對路徑。
- `--result-root` 與 `--database-root` 是舊來源根，`--entry-result-root` 是新 entry 根。新舊 result root 可以相同，但新 entry 與兩棵來源樹互不包含。
- `--source-chip`、`--source-qubit`、`--name` 各是一個安全的單一路徑段，限制見 [`validate_segment`](../migrations/storage_migration/paths.py)。來源與目的路徑、`--qubit-kind` 都由操作者確認。
- `--backup-parent` 指定 `<checkout-name>-backup/` 的上層目錄。實際備份根須在 repo 外，與來源、目的互不重疊。備份路徑及來源樹中的 symlink、非一般檔案會阻擋遷移。
- 新 entry 尚不存在，或由同一工具的初始化 ownership／manifest 擁有。工具拒絕認領任意既有 entry，即使內容看似相同。

應急工具或人工留下的半份 entry，先保存新舊兩邊的完整副本與 hash。將來源、目的、既有 ID 與差異交給維護者確認接手方式，保留已有有效資料，不刪 entry 強迫重跑。手動 `sha256sum` 清單與工具的 typed JSON 清單不是同一格式，不能當作 resume 依據。

## 先執行 dry-run

以下指令只規劃，不建立備份、entry、暫存檔或樣本表，不寫報告，也不刪來源。將範例路徑、kind、欄名與單位換成來源證據支持的值：

```bash
uv run --directory <checkout> --no-sync -- python -m migrations.migrate_storage \
  --repo-root <checkout> --backup-parent <external-backup-parent> \
  --result-root <checkout>/result --database-root <checkout>/Database \
  --entry-result-root <checkout>/result \
  --source-chip <chip> --source-qubit <qubit> --name <new-entry> \
  --part all --qubit-kind qubit/fluxonium \
  --assume-flux-unit mA --assume-jpa-flux-unit V \
  --sample-value-column "calibrated mA" --sample-source-unit mA \
  --dry-run
```

`--part all` 同時處理 parameters 與 data，也可分開指定 `--part parameters`、`--part data`。若 data-only 報告附屬檔在等 point，先跑 parameters，再重跑 data。判定見[遷移規格〈來源檔案與目的〉](../migrations/storage_migration/README.md#來源檔案與目的)。

四個欄位／單位宣告各有用途：

| 選項 | 使用方式 |
| --- | --- |
| `--assume-flux-unit` | 只補 global 磁通組與 predictor 缺少的單位證據，報告標「假設單位」。不換算 component 數字。 |
| `--assume-jpa-flux-unit A\|V` | 獨立補 JPA 缺少的單位證據。缺此宣告就保持 pending，不借 global 假設。 |
| `--sample-value-column` | 指定 legacy CSV 的值欄。依來源填寫，不從欄名推論語意。 |
| `--sample-source-unit` | 獨立宣告 legacy CSV 的 A／mA／V／mV 座標單位，不借 global 假設。 |

V2 CSV 自帶 `dev_value/dev_unit`，不需 legacy CSV 宣告。假設單位只補缺證據，不能修補非法或互相衝突的明示單位。首次 dry-run 與正式執行使用相同宣告。

用 `--run-evidence <file>` 提供歷史 run 事實，不填 disk schema。路徑日期、mtime、目前設定與裝置狀態都不能代填。JSON envelope 與來源路徑欄位見 [`MigrationRunEvidenceDocument` 與 `LegacyRunEvidence`](../migrations/storage_migration/models.py)。必要的 tag、cfg、未知時間及保全條件見[遷移規格〈Native 歷史證據〉](../migrations/storage_migration/README.md#native-歷史證據)。

核對 stdout JSON report 的來源去向、pending 原因、備份與目的路徑。要用程式讀取報告時，見 [`MigrationReport` 的欄位契約](../migrations/storage_migration/models.py)。確認後移除 `--dry-run`，其餘參數保持相同。

## 正式執行與備份

正式執行先完整備份兩棵來源樹，包含空目錄，再逐檔驗 SHA256，驗證通過才建立 entry 並發布資料。省略 `--backup-parent` 時使用 checkout 平行的 `<checkout-name>-backup/`。

```text
<external-backup-root>/
├── result/<chip>/<qubit>/
├── Database/<chip>/<qubit>/
└── migration-records/<chip>/<qubit>/
    ├── result.sha256
    ├── Database.sha256
    ├── migration-initialization.json
    └── migration-report-<UTC-date>.json
```

兩份 `.sha256` 是包含路徑、檔案 hash 與目錄的 typed JSON。共用備份前，依[遷移規格〈備份與初始化〉](../migrations/storage_migration/README.md#備份與初始化)核對鏡像能否重用，並分辨暫存 entry、正式 entry 與後續才建立的 Database。

## 核對結果與 pending

新 entry 位於 `result/<new-entry>/`，資料輸出位於 `Database/<new-entry>/`。逐項審閱報告與實際結果：

- global parameters、points、libraries 與分析 JSON 的值都有來源。磁通數字有明示單位或報告中的假設宣告。
- predictor、dispersive、T1 與 samples 已轉換，或逐項列 pending；未知欄位仍可在目的容器與報告指定的位置讀到。
- 按[遷移規格〈來源檔案與目的〉](../migrations/storage_migration/README.md#來源檔案與目的)核對圖、未轉檔案、Labber 原檔與 Native 結果的位置。[匯入的歷史 Run](../migrations/README.md#legacy-resultdatabase--native-storage)不能直接在現行量測 GUI 或 Notebook 載入。
- 核對 Native 的時間與 run_id 是否有歷史證據；未知值和「遷移賦值」見[遷移規格〈Native 歷史證據〉](../migrations/storage_migration/README.md#native-歷史證據)。
- Legacy CSV 有非法或缺證據的列時，合法列照常轉換，完整 CSV 另保存在新 entry 的 `samples.csv`。Pending 按來源列定位。
- 用 GUI 或 Notebook 開啟 [spectrums v3](storage-format-history/fluxdep-spectrums-v3.md)正式檔。若報告另列 `spectrums.legacy.hdf5`，按[遷移規格〈Processed spectrum mapping〉](../migrations/storage_migration/README.md#processed-spectrum-mapping)核對未轉原文。

逐項讀 pending，記下缺哪項證據、原文保在哪裡。不要把保全原文當成轉換成功。

## 中斷與完成後重跑

若已執行[舊匯入 run 目錄改名](storage-format-history/2026-12-14-legacy-run-names.md#預覽與套用)，不要再對該 entry 重跑 `migrate_storage`。

中斷時保留 entry、工具暫存檔、manifest 與備份，重跑原指令。兩部分分開執行時，第二次只改 `--part`。可明填 `--resume`，但不是必填。尚未固定 Native run assignment 的 pending 項可補 evidence。新版按 `entry_id` ownership 欄位辨識舊 manifest、report 或 initialization，不按版本號推測。遇到這種檔案會指名並拒絕，不轉換或刪除資料。沒有自動接手方式；請用產生該檔的舊版完成，或確認狀態後自行處理。

完成後可用原指令加 `--dry-run` 重驗，從回傳報告的 `skipped` 核對 `source`、`destination`、`comparison` 與 `summary`。重跑要求哪些宣告固定、如何重驗既有產物，見[遷移規格〈Publication、重跑與清理〉](../migrations/storage_migration/README.md#publication重跑與清理)。重驗也會比對仍存在的來源，放回不同內容會報差異。

## 差異與 exit status

| Exit | 含義與操作 |
| --- | --- |
| `0` | 執行成功，相同目的已略過。仍須逐項審閱 pending，exit 0 不表示全部檔案都已轉格式。 |
| `2` | 輸入或安全差異。Stderr 列來源、目的、比較種類與預期／實際摘要。保留兩邊內容，人工確認。 |
| `1` | 執行或 I/O 故障。保留現有狀態，排除故障後以原宣告重跑。 |

不同內容包含合法人工改值。差異診斷不覆寫目的、manifest 或原報告。需要保存 stdout／stderr 時，另存到獨立檔案，不指定受檢檔案作為輸出。

舊工具 manifest 缺文件 baseline 時會報「缺比較依據」並 exit 2。請維護者人工比對，或經使用者確認後在新備份上重新遷移。

## 來源清理與後續使用

在新 entry 的 `records/migration-state.json` 核對 `cleanup_phase`。值為 `complete` 才表示本次來源清理已完成。何時會刪除本次兩棵舊來源、哪些差異會擋住清理，以及永久 pending 要到哪裡找，見[遷移規格〈Publication、重跑與清理〉](../migrations/storage_migration/README.md#publication重跑與清理)。其他 qubit、上層 chip 及共用備份根保留。

自動報告保存在備份根的 `migration-records/<chip>/<qubit>/migration-report-<UTC-date>.json`。完成清理後，新 entry 的 `records/` 另存日期報告，同處的 `migration-state.json` 保存固定身分與比較依據。可用 `--report <external-file>` 選獨立外部報告位置，不能寫入來源樹或備份鏡像。

清理中斷時，保留備份與 manifest，重跑原指令以收尾。

遷移未完成時不要改 entry 名稱。完成後若要改名，先查 [ResultEntry 的改名邊界](../lib/zcu_tools/resources/entry/README.md#resultentry)確認哪些檔案不會搬移。以新名重新開啟後，新 Run 的 Save 寫到新名稱的 Database。
