# 離線遷移工具

**讀者：** framework-dev、agent。查閱離線轉換工具的公開 API、格式契約與內部規格入口。

## 資料狀態 → 工具 → 結果

| 資料狀態 | 工具與操作說明 | 結果 |
| --- | --- | --- |
| 舊 `result/<chip>/<qubit>`／Database | [`migrate_storage`](../docs/storage-migration.md) | Native entry、原文保全、備份與 pending 報告 |
| Native 舊文件檔名 | 原長期 CLI 的 [`--scope filenames`](../docs/parameter-upgrades.md#先改檔名再升級內容)，先改名再跑 components | 備份後只改名，bytes 不變，新舊並存拒絕 |
| Native 舊 component YAML 或未標版文件 | 長期 [`upgrade_parameters.py`](../docs/flux-migration.md)，預設 dry-run | 完整分類後 v1→v2→v3，不補 records；先在副本核對 |
| Library 2.0／2.1 module 的頂層 `desc` | [`migrate_module_desc`](#module-描述--metadata) | 逐檔預覽。套用時先備份原檔，再搬到 `metadata.desc`。已有該 key 的條目不改。 |
| 歷史匯入中只有 run_id 的目錄 | [`python -m migrations.rename_legacy_runs`](../docs/storage-format-history/2026-12-14-legacy-run-names.md#預覽與套用) | 每次預覽一個 Database entry；加 `--apply` 才改名，檔案與匯入報告不變。 |
| v2 或未標版的 Fluxdep spectrum collection HDF5 | [`python -m migrations.upgrade_spectrums`](../docs/storage-format-history/fluxdep-spectrums-v3.md#離線升級) | 預設只預覽；`--apply` 備份原檔，再替換成已驗證的 v3 |
| 舊樣本 CSV | [`sample_csv`](#sample-csv--jsonl) | JSONL 樣本歷史，保留來源 CSV |
| Container 3.x 舊 Zigzag gain | [Zigzag gain 另存指南](zigzag-gain.md) | 現行 Load 可讀的 Native 結果；原始 cfg 保留但不能重跑 |
| Record 舊 `dev_value/dev_unit` | 同一長期 CLI 的 [`--scope records --device-name`](../docs/record-device-upgrades.md) | Operator 宣告的 `devices.<name>` 值，不合成 frame/component |
| Device 改名或改接線 | [人工改名／重校準流程](../docs/record-device-upgrades.md#改名與改接線) | Component 更新，歷史 record 名稱與 frame 不變 |

Component 的 [版本與備份語意](../docs/parameter-upgrades.md) 與一次性舊 repo 匯入分開。Runtime 與 shipped storage mapping 都使用 v2。完整 seed／value batch 在目前 schema 驗證前轉換，直接發布 v2。

支援的檔案與格式就轉換，不支援的就原樣保留。欄位也一樣，未知欄位以原名原值留在新容器，報告區分已轉換與原樣保留。Pending 僅用於支援項目缺必要證據而無法轉換，原文仍須可見。非法輸入與安全衝突仍須回報，不當成成功。

本目錄提供使用者明確執行的舊資料轉換。正常量測 runtime 不 import migrations。工具不操作硬體，也不替使用者選擇來源檔或推論單位。

只為遷移存在的程式、對照表與宣告都放在本目錄，不放進 `zcu_lab` 或 `lib`。遷移完成後，刪除整個 `migrations/`（連同 `tests/migrations/` 與 `docs/storage-migration.md`）即可，不需要到其他目錄找殘留。使用者於 2026-10-14 表示：「我自己會預期，我遷移完後刪除migrations就可以了」。

## Legacy result／Database → native storage

`migrations.storage_migration` 擁有離線轉換、歷史 evidence 與可續跑 publication。Caller 明填 mapping 與 native 驗證，不接正常 runtime。`migrations.legacy_labber.load_legacy_labber_payload` 以明確 disk schema 讀取 single 或 marker-qualified grouped Labber。未標記多 log 以 caller 的 schema 變數順序對應 root、Log_2 等，各自嚴格驗證 label、單位與 shape，不猜 variable identity 或單位。

CLI 以 `python -m migrations.migrate_storage` 執行。同來源、同宣告且目的路徑未改時可直接重跑，中斷補缺，完成後逐項重驗；`--resume` 仍可使用。相同目的以 typed `skipped` 列出且不重寫，不同目的以 `MigrationInputError.differences` 定位並 exit 2，不改目的、manifest 或原報告。YAML／JSON 按 owner typed 語意比較並保留 unknown raw，binary／JSONL 按已驗 SHA256。操作授權、dry-run、pending 與 resume 步驟見 [operator CLI 指南](../docs/storage-migration.md)，框架邊界見 [storage migration README](storage_migration/README.md)。具體 mapping 在 `storage_mapping.py`，固定 native declarations 在 `migration_experiments.py`，兩者都只為遷移存在，跟本目錄一起保留或刪除。`lib` 與 `zcu_lab` 都不 import 本目錄。

Mux／單 qubit 的 Ramsey、Echo 共四個歷史 Labber 宣告由 [`migration_experiments.py`](migration_experiments.py) 固定，不從現行 Native 或 Labber 匯出選集推導。
Mux 讀三個歷史 log，核對 Tone 原順序，把實際 detune 存入 Native 的 `docs/run_values`，保留原始 Labber carrier log，但 typed Load 的 carrier 只取歷史 cfg。單 qubit 讀一個歷史 log，將實際 detune 寫為 null，不以 cfg 名目值補入。
兩個共用 tag 的歷史 Labber 身分改為原樣保全，詳見[歷史身分](storage_migration/README.md#native-歷史證據)。
Fluxonium profile 使用 `1.32`，transmon 使用 `1.33`。新工具不續跑舊 revision 的 manifest，也不復用其中已分配的 Native 路徑。

MIST gain 的歷史 `mist/gain / PowerDepCfg` 單 log 宣告同樣由 [`migration_experiments.py`](migration_experiments.py) 固定；[兩種 profile 的合成等價驗收](../docs/discussions/2026-11-23-mist-legacy-labber-equivalence.md#依據)當時維持 fluxonium `1.28`、transmon `1.29`，不是一般免升版規則。

Operator 的路徑、授權、dry-run、備份與重跑程序見 [storage migration CLI 指南](../docs/storage-migration.md#確認路徑與授權)，欄位與單位宣告見 [先執行 dry-run](../docs/storage-migration.md#先執行-dry-run)。
磁通與樣本的來源優先序、pending 與覆寫規則由 [storage mapping](storage_migration/README.md#meta-欄位對照) 和 [samples mapping](storage_migration/README.md#samples-mapping) 擁有。

根 `module_cfg.yaml` 寫成 global 的 `library.yaml`，entry 與 point 參數直接產出 `parameters.yaml`。Exps 外的 `image/` 保留完整來源相對路徑，發布到 `result/<entry>/figures/`。其他未支援 result 檔與 `autofluxdep_runs/**` 保留在新 result entry 的相對位置，exps 附屬未知檔放到對應 point。Database 未支援檔保留 entry 相對位置，所有 Labber 原檔則統一放 `Database/<entry>/Labber/<來源相對路徑>`，不依 native 轉換成功與否分流。支援且驗證通過的來源另產 Native；支援但缺證據的來源列 pending。明確只保全的歷史身分不列 pending。CSV 有無法轉換的列時，合法列照常寫入樣本表，另將完整原文保存在 `result/<entry>/samples.csv`。`params.json` 不在新 entry 留副本，原文由完整備份保存。

原樣保全只標 `preserved`，不代表已轉成 native 或可由分析工具解析。首次執行在備份及 entry 寫入前預檢保全目的。與新格式保留位置、其他來源的目的或既有檔案有同名及祖先／後代衝突時，工具列出來源與目的並停止，不覆寫、不改名。Resume 只重用 manifest 擁有且 hash 一致的發布，沿用 prepared publication 的既有復原協定。Data-only 不預建缺少的 point；附屬檔保持 located pending，parameters 建 point 後再 resume data。未完成保全發布不得清理來源。

## Module 描述 → metadata

先傳入要遷移的 `library.yaml`。可一次指定多個 global 或 point 檔案；工具不掃描目錄。預設只列出各檔的條目路徑、舊值與新位置，不改檔。

```bash
uv run --directory <checkout> --no-sync -- python -m migrations.migrate_module_desc /path/to/library.yaml
```

核對預覽後加 `--apply`。工具把原始 bytes 備份到專案旁的 `<專案根>-backup/`，再原子替換單一來源檔。可用 `--backup-root` 指定其他位置；若來源不在專案的 `result/` 或 `Database/` 中，請明填這個選項。工具印出備份路徑；要復原時，保留目前檔案的副本，再用該備份還原原檔。

只搬 module 自身與 inline 子 module 的描述，包含 `gates` 裡的 CZ 與它的兩支 inline pulse。保留其他 metadata、header、波形與未改動條目的值。有 `metadata.desc` 的條目整條不改，即使兩個值相同，或現有值是 null。其他條目仍可更新。沒有 `desc` 的檔案列為 `skipped`，不寫檔、不另建備份。

Exit 0 代表預覽、套用或略過；1 代表有衝突條目；2 代表輸入或 I/O 失敗。各檔獨立處理；後續檔案失敗不回滾先前檔案。

## 舊 Zigzag gain → native

`migrations.convert_zigzag_gain` 按順序辨識 experiment tag、量測 layout 和 cfg。只有辨識出 `twotone/ge/zigzag_sweep` 的舊 `signal` 版面，並從 `LegacyLabberCfg` 1.x 找到唯一的 `sweep.gain`，才另存為現行 gain 格式。工具先用 `datafile.read_variable` 讀實際 IQ 和座標，再查 cfg。壞 cfg 或無關內容不抹去已確認的 tag、資料版面或數值核對。

現行 gain 宣告 [`ZigZagScanGainExp.AXES_SPEC`](../zcu_lab/v2/twotone/zigzag_scan/gain.py) 定義目的 tag 和資料版面。轉換器用既有 Native Load 契約驗證結果，不另做 runtime reader。另存保留原 `vars.signal` 路徑、資料與引用，追加現行 `vars.data`。原 cfg envelope 原樣保留，不拿現行預設替換。命令和回報見[另存指南](zigzag-gain.md)。

2026-12-02 的切換按使用者的要求決定順序：「我认为迁移的重点， 第一个是实验的识别。再来是数据的识别， 最后才是 confi 这类 metadata 的识别。后者的问题不应该影响前者的读取，你可以参考这个设计理念」。選項和先例見[討論快照](../docs/discussions/2026-12-02-zigzag-gain-offline-cutover.md)。

## Sample CSV → JSONL

`migrations.sample_csv.convert_sample_csv` 接受一或多份 CSV、已開啟的 `ResultEntry` 與元件名，追加到該條目的 `records/components/<component>.jsonl`。來源位元組不變。公開函式回傳 `MigrationReport`，列出追加列數、待判斷列及原因、輸出路徑與 `preserved_fields`。`plan_sample_csv` 使用相同欄位與單位宣告，回傳 `SampleCsvPlan(rows, pending, preserved_fields)`，不取得 entry 或寫檔。Storage migration 與直接追加工具共用這個 owner 規劃介面。

```python
from migrations.sample_csv import convert_sample_csv

report = convert_sample_csv(
    ["old.csv"],
    entry=entry,
    component="Q1",
    dev_value_column="calibrated mA",
    source_unit="mA",
)
```

v2 CSV 已有 `dev_value` 和 `dev_unit`，不需提供 legacy 參數。舊格式必須明填來源欄位與 A／mA／V／mV；標題的單位文字不作推論。座標驗證與縮放重用 sample table owner。已知 measurement 欄位改名並保留原工作單位，空量測值寫 null。未知欄位以原名原字串保存在 JSONL 根層，空字串與空白也不改，不猜數字或改名。例如 `comment=Manual Added` 不改成 `Tcomment`。非法座標或量測值、缺少必要單位宣告的列仍不寫入，報告列出位置與原因。

原欄名若碰到 `run_id`、`point`、`source`、`at`、`component` 或 canonical 量測名稱，原名原字串寫進該列的 `legacy_fields` mapping，不覆寫 converter 產生的值。來源本身的 `legacy_fields` 欄也存在 mapping 的同名 key。例如 `T1 (us)` 轉成數字 `t1_us`，原欄 `t1_us` 則存到 `legacy_fields["t1_us"]`。

每筆 `PreservedCsvField` 記錄來源檔、從 1 起算且不含 header 的資料列號、原欄名與原值、synthetic run_id，以及 `destination_keys`。目的以 literal JSON keys 序列表示，`("extra.with.dot",)` 是根層的一個 key，`("legacy_fields", "t1_us")` 才是兩層位置。它只表示原樣保留，不宣稱已理解欄位語意。Storage migration 的 `preserved_sample_fields` 另附每筆欄位的 JSONL `output_path`，dry-run、正式報告與 manifest 都保留這份資訊。

合成 key 為 `legacy-<Path.stem>-<資料列號>`。列號從 1 起算，不計 header。來源為 manual，point 預設為 null，可明填。同次輸入 stem 重複時，寫入任何列前拒絕。再次執行時，同 key 且整列內容相同就略過，不追加歷史；不同則以 typed 差異拒絕，整批在追加前先核對。既有 `at` 沿用，不重新產生時間。這只約束 converter 的 synthetic keys，不改樣本 owner 讀取最新整行的 history 契約。不提供批次 rollback 或並行 writer 保證。

CLI 使用既有 Result／Database 條目：

```bash
uv run --directory <checkout> --no-sync -- python -m migrations old.csv \
  --result-root <result-root> --database-root <database-root> \
  --entry <entry-name> --component Q1 \
  --dev-value-column "calibrated mA" --source-unit mA
```

CLI 在 stdout 輸出 JSON report，`skipped` 列出略過的相同 synthetic rows。有差異時 stderr 列來源、JSONL 目的與預期／實際內容，exit 2，既有歷史不變。有待判斷列時 exit 1，全部轉換或略過時 exit 0。I/O 與設定錯誤直接回報。使用者應先核對合成資料試轉結果，再自行安排真實資料遷移。
