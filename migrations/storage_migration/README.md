**讀者：** framework-dev、agent。維護舊 result／Database 的欄位對照、歷史證據與檔案發布，或核對一筆舊資料會被搬去哪裡。

# `migrations.storage_migration` 離線遷移

本文說明來源與目的的欄位對照。操作前先讀 [Storage migration CLI 指南](../../docs/storage-migration.md)的[路徑與授權](../../docs/storage-migration.md#確認路徑與授權)與[預覽](../../docs/storage-migration.md#先執行-dry-run)。中斷續跑或完成後重驗時，再讀[重跑步驟](../../docs/storage-migration.md#中斷與完成後重跑)。

套件公開 [`migrate_storage`](converter.py)、[`load_run_evidence`](evidence.py) 與[輸入及報告型別](__init__.py)。[CLI 組合根](../migrate_storage.py)提供明示 mapping、entry kind 註冊、分配 Run ID 前的 cfg 驗證及發布後的[歷史 Native 驗證](../README.md#legacy-resultdatabase--native-storage)。套件使用 experiment 的 metadata 型別，但不匯入具體 lab 定義。

- [ADR-0072〈分層〉](../../docs/adr/0072-module-boundaries.md#分層)區分離線工具與 runtime。
- [ADR-0090〈失敗路徑與遷移邊界〉](../../docs/adr/0090-working-document-validation.md#失敗路徑與遷移邊界)說明整批轉換後才驗現行 schema 的規則。
- [ADR-0063〈設定快照與 Acquired 事實〉](../../docs/adr/0063-persistence-ownership.md#設定快照與-acquired-事實)說明 Native 快照與歷史事實的邊界。

核對報告時，按來源找對照：

- 工作文件：[Global 與 point](#global-與-point-mapping)、[Module library](#module-library-mapping)。
- 歷史資料：[樣本](#samples-mapping)、[分析檔](#分析檔-mapping)、[已處理的頻譜](#processed-spectrum-mapping)、[Native 歷史證據](#native-歷史證據)。
- 發布中斷：[備份與初始化](#備份與初始化)、[重跑與清理](#publication重跑與清理)。

## 來源檔案與目的

路徑分別相對於舊 qubit 或新 entry 根。Q、R、J 是 mapping 明示的元件，不從檔名推論。公開宣告見 [`storage_mapping.py`](../storage_mapping.py) 與 [`migration_experiments.py`](../migration_experiments.py)。

| 舊來源 | 新目的 |
| --- | --- |
| 根 `meta_info.json` | `parameters.yaml` 的正式欄位及 `general.ext` |
| 根 `params.json` 的 fit | `predictors/<Q>.json`、`dispersive/<Q>.json`、`t1_curve/<Q>.json`；未轉欄位進 global 的 `components.<Q>.ext.legacy_params`，完整原檔留備份 |
| 根 `module_cfg.yaml` | Entry 的 global `library.yaml` |
| `exps/<sub>/` 或舊直屬 child 的 meta／library | `points/<sub>/parameters.yaml`、`points/<sub>/library.yaml`；兩種來源同名時拒絕 |
| `exps/<sub>/image/*.png` | `points/<sub>/figures/<原檔名>` |
| Exps 外的 `image/` | `figures/<來源相對路徑>` |
| `samples.csv` | `records/components/<Q>.jsonl`；有待轉列時另保全完整 `samples.csv` |
| `data/fluxdep/spectrums.hdf5` | 同相對位置的 v3 檔案，未轉原文另存 `spectrums.legacy.hdf5` |
| Database 的 Labber 檔 | `Labber/<來源相對路徑>`；通過歷史與 Native 驗證的來源另產 `runs/<experiment>_<run_id>/data.h5` |
| 其他未支援 result／Database 檔，含 `autofluxdep_runs/**` | 各新根的原相對路徑；point 附屬檔保留在對應 point 的相對位置 |

Data-only 不建立缺少的 point。附屬檔先列為有來源位置的 pending，parameters 建 point 後再重跑 data。保全檔案的 bytes 不變。報告以 `preserved` 標示未轉換的檔或欄位，不代表 runtime 能讀；只有支援而缺必要證據時才列 pending。非法輸入與安全衝突不能當作已處理。

[`preservation.py`](preservation.py) 在首次備份前及重跑寫入前預檢目的。保留位置、其他來源、既有檔或祖先／後代路徑相撞就報出來源與目的，不改名或覆寫。只有同一 manifest 認領且 hash 一致的檔案可以重用。

## Global 與 point mapping

建立 seed 時先以 mapping 的 `components` 取代基底文件的元件區。匯入一組值時，基底改用當前 global 或 point 草稿，轉入的值取代同路徑的整個欄位。兩者都先把完整文件交給 [`MigrationMapping.parameter_transform`](models.py) 純轉換，再以 `ParameterDocument` 驗證；保留未填和明填 null 的差別。Seed 驗證失敗就停止；一組值失敗則保留該組原文並列 pending，不提交部分欄位。Callback 的 notes 不進 YAML，報告按實際目的位置去重。Shipped mapping 共用 lab 的純轉換，驗證並發布 v3，不發布中間版。`flux_dev` 的明示來源、offset 優先序與 point 覆寫見 [Flux 升級指南〈Storage 匯入的來源與覆寫〉](../../docs/flux-migration.md#storage-匯入的來源與覆寫)。缺裝置名稱的 period 診斷見 [Flux 升級指南〈核對分類與診斷〉](../../docs/flux-migration.md#核對分類與診斷)，不因此列 pending。框架只呈現 callback 的診斷，不解讀 lab 欄位。

### Meta 欄位對照

頻率為 MHz，時間為 us。磁通的數字不換算；下表的舊 flux logical path 是批次轉換的輸入，不是 v3 持久欄位。

| 舊 key | 新 logical path |
| --- | --- |
| `q_f`、`qf_w`、`t1`、`t2r`、`t2e` | `Q.freq`、`Q.kappa`、`Q.t1`、`Q.t2r`、`Q.t2e` |
| `r_f`、`rf_w` | `R.freq`、`R.kappa` |
| `qub_0_1_ch`，同檔缺此 key 才用 `qub_ch` | `Q.wiring.ch` |
| `lo_flux_ch`、`res_ch`、`ro_ch` | `Q.wiring.lo_flux_ch`、`R.wiring.ch`、`R.wiring.ro_ch` |
| `flux_unit`、`cur_A` | `general.ext.flux_unit`、`general.ext.flux_value` |
| `flx_half`、`flx_int`、`flx_period` | `Q.flux_half`、`Q.flux_int`、`Q.flux_period`，整批轉換後保存 `offset`／`period` |
| `local_flux_unit`、`jpa_flux_unit`、`best_jpa_flux` | `Q.flux_unit`、`J.flux_unit`、`J.flux` |
| `t1err`、`t2r_err`、`t2e_err` | 對應 `Q.t1`、`Q.t2r`、`Q.t2e` 的 metadata `stderr` |
| `pi_gain`、`pi_len`、`pi2_gain`、`pi2_len` | 與本 context 的明示 library candidate leaf 比對；同值去重，不同、缺席或無法求值則留 `Q.ext.<原 key>` |

- 未映射的 key 以原名原值留在該 global／point 的 `general.ext`。`legacy_meta_info`、`legacy_module_cfg` 這兩個保留名稱放進 `general.ext.legacy_meta_info` 的同名 key。撞到成功寫入或由 global 繼承的正式 ext 目的時，不覆寫；不同值移入 `legacy_meta_info`，同值才去重。比的是成功 projection，不是碰巧相等的其他值。
- 落選的 `qub_ch` 或舊別名同樣要有正式目的且同值才去重。已知別名為 `readout_f` 對 `R1.freq`、`flx_bias` 對 `Q1.ext.flux_bias`。不同值或沒有對應正式目的的舊 key 留原文。Pi scalar 以明示 library candidate 比對，不按 active slot，也不借 global library 認領 point 值。去重報告指向正式檔案與欄位。
- 全域磁通組 `cur_A`、`flx_half/period/int`、`flux_bias` 的單位依序取同檔 `flux_unit`、根 meta_info、根 params、操作者假設。根 meta_info 與 params 的同層明示單位衝突時，整組 pending。JPA 只取同檔 `jpa_flux_unit`、根 meta_info 或獨立的 A／V 假設，不借 qubit 假設。報告指名來源或標記「假設單位」。
- Point 的明示單位優先；改單位時同筆 edit 清除同組未被覆寫的繼承值及其 metadata。Nullable 欄位置 null、ext 移除 key，其他組不動。`local_flux_unit` 只照抄，不證明數值單位或觸發清除。磁通組缺單位證據，或 lab 轉換與 `ParameterDocument` 驗證任一步失敗時，整組列 pending。`local_flux_unit` 若不符合目的元件的欄位驗證，也列 pending。兩者都將來源 JSON 的原 key/value 保存在 `legacy_meta_info`，不用解析失敗後的值取代原文。

### 欄位保全報告

`MigrationReport.key_mappings` 用 `action="preserved"` 標原樣保全，`remove` 標同值去重。逐項記 literal `source_keys`／`destination_keys` 與實際目的 `new_file`；保全列的 `new_path=None`，例如 `unknown.section` 是一個 key，不拆層。正式轉換列只記錄實際轉入的 subtree。比較同檔雙來源時另記 `compared_source_keys`；不同值保留並報兩來源和值。若缺可保存原文的 ext 位置，列 pending，不聲稱已保全。Dry-run 與正式遷移走同一套定位，manifest 保留報告。

## 分析檔 mapping

### 分析檔欄位對照

| 舊值 | 正式欄位或處理 |
| --- | --- |
| `fluxdep_fit.params.EJ/EC/EL` | Predictor `model=fluxonium`、`params.EJ/EC/EL`，GHz |
| `fluxdep_fit.flux_half/flux_period/flux_bias` | Predictor v2 frame，保留 signed period；證據不足列 pending，不補零 |
| `fluxdep_fit.flux_int` | Alignment 原值留在 `legacy_params` |
| 根 `params.EJ/EC/EL`、`half flux`、`period`、`flux_bias` | Predictor energies 及同一套 v2 frame |
| `dispersive.g/bare_rf` | Dispersive 同名 params，GHz |
| `fluxdep_fit.plot_transitions` 或根 `allows` | Dispersive `params.plot_transitions`，原 annotations 不改名或重算 |
| `t1_curve_fit` | `t1_curve` params，保留 active、null 和缺項差別 |
| 各 section 的 `timestamp`，只有根 `allows` 時取根 `timestamp` | 分析檔 `source.created_at`，只採可證實的含時區時間 |

- `params.json` 必須能對應到唯一 qubit，否則整份 pending。Converter 先建立正式分析檔，再把未轉原文存入 global ext，不在新 entry 另存整份 `params.json`。Points 繼承該 YAML 後獨立編輯，不參與原文去重。Meta_info 優先於 params；不同值保留兩來源並報 pending。成功轉換的欄位與已空的已知分支不雙存；未知空 object／list 仍保留。
- 根層舊 fit 與 `fluxdep_fit` 並存時，採後者，同值去重、不同值保留。兩處都有 transitions 時也採 `fluxdep_fit.plot_transitions`，根 `allows` 只保留不同或無對應的 leaf。僅有 transitions 時仍產生 dispersive 檔，不補 g 或 bare_rf。
- Predictor 共用[Predictor v2〈明確升級〉](../../docs/storage-format-history/predictor-v2.md#明確升級)的完整仿射證據規則。只有 EJ 或 EL 的支援子集仍可轉，陌生參數保留；只有 EC 加陌生 key 或只有陌生 key 就原樣保全、不列 pending。明示未知 model、缺或非法 half／period／bias、零 period，均不發布 predictor，保留原文並列 pending。Predictor 單位只取 params 根或 fit，兩處都沒寫才可用假設；不借 meta_info。缺值或明示 null 採 `native`，非空單位原樣保存，衝突或非法則 pending，不換算。
- 分析檔不補 `source.run_id`。`source.created_at` 經 [`proven_created_at`](analysis_files.py) 驗證，只接受有效的 `YYYY-MM-DDTHH:MM[:SS[.ffffff]]` 加 `Z` 或 `±HH:MM`，小數秒一至六位。無法驗證就寫 null 並列有來源位置的 pending。兩個 nullable 欄位仍須存在。
- Dispersive 與 Predictor 用 [resources owner](../../lib/zcu_tools/resources/README.md)驗證並重讀。T1 檔案的完整欄位見 [`T1CurveFile`](t1_curve_file.py)，runtime 不讀寫。`params.params` 的 keys 決定 T1 active 參數；`fixed/free/bounds/stderr/init` 只可引用 active 名稱。`Temp` 用 K，`Q_cap`、`Q_ind`、`x_qp` 無單位。

## Module library mapping

| 舊來源 | 規則 |
| --- | --- |
| 根或 point 的 module／waveform | 按 mapping 明示的 family 與目的 library key 轉成 [cfg_model 的持久 Spec](../../lib/zcu_tools/cfg_model/README.md)。Cfg owner 按 mapping 改寫 Spec 的具名子引用。Slots 選 mapping 次序中首個成功的 Spec。 |
| 完整的舊 pulse shape 缺 type | 補 `pulse`，不按名稱猜；歷史 phase、pre_delay、post_delay 預設 0.0。 |
| 舊 `base` | 轉為 `readout/pulse`。`pulse_cfg.ch` 改 `gen_ch`，平鋪 `ro_ch/ro_length/trig_offset`。`ro_freq` 缺席或等於 `pulse_cfg.freq` 才共用 freq；否則整項保全並列兩頻為 pending。 |
| 舊 `bath` | 轉為 `reset/bath`，各自轉三個具名子 pulse。 |
| Module `desc` | 搬到 `metadata.desc`；已有該 key 則保全原文並列 pending。 |
| 成功 Spec 的未知欄位樹 | `general.ext.legacy_module_cfg[原 section][原 name]`；成功 leaf 不雙存。未知 family、無 mapping 或未知 section 保全整份原文，不列 pending。 |

缺必要欄位或 child mapping、已知 expression 無法求值時保留該 context 原文並列 pending。Arb asset key 不變；不搬 asset，不保證 Spec 都能展開為執行用的 Cfg。

根庫屬 global。新 point 複製 global 參數，但用自己的空 library，不複製 global library 或 aliases。未完成遷移時清除 point 自庫不能解析的繼承 slots；有效引用保留，成功的 child module 再依 mapping 覆寫。空庫不捏造引用，仍比較基準內容及 inventory。Dry-run 不取得目的 handle；`new_file=None` 的規劃列不等於 pending。

## Samples mapping

整樹匯入以唯一 qubit 選定 sample table，再呼叫 [Sample CSV 的只讀規劃介面](../README.md#sample-csv--jsonl)。找不到唯一元件就列 pending。樣本的座標證據不借用匯入參數的 global flux 假設。有效列寫入暫存 JSONL，再以 manifest 記錄 hash、準備與發布狀態，不向正式目的 append。沒有有效列不建 JSONL；任何待轉列都使完整 CSV 另行原樣發布。`preserved_sample_fields` 逐格記來源檔、資料列、欄名與原值，以及目的 synthetic run ID、literal keys 和 JSONL 路徑。

Manifest 保存兩組假設單位及 CSV 欄位、單位這四項宣告。重跑在任何寫入前核對；宣告或已發布的 JSONL hash 不同就拒絕，不覆寫、不再追加。Dry-run 不建 entry、temp、樣本表或備份。

## Processed spectrum mapping

| 舊位置 | v3 欄位 |
| --- | --- |
| 舊譜群組名 | `source` 原名，不補路徑 |
| `mA_c`、`period` 或中繼格式的 half、period datasets | `alignment` 保存 half 與 period，integer 為 `half - period / 2` |
| 未記錄的裝置／單位 | `device=unnamed_device`、掃描軸單位 `native` |
| `spectrum/mAs`、`points/mAs`；中繼格式的 `dev_values` | 同 section 的 `dev_values` |
| `spectrum/fpts`、`points/fpts`；中繼格式的 `freqs` | 同 section 的 `freqs_ghz`，不換算 |
| `spectrum/data`；中繼格式的 `spectrum/signals` | `spectrum/signals`，device-major |
| `type` attr | `spec_type` 為 OneTone 或 TwoTone，缺省為 TwoTone |

[`processed_spectrums.py`](processed_spectrums.py) 要求正 period，依非平方 shape 或歷史 processing 規則定軸。Frequency-major 轉置；平方且無版本證據則保留並列 pending。複數保留 dtype，實數虛部置零。依 [v3 契約](../../docs/storage-format-history/fluxdep-spectrums-v3.md)重算 flux，不補舊檔沒做的選點、選區或搜尋。報告用 `source` 與分析模型欄位定位，不靠 HDF5 群組編號。

未轉 datasets、attrs（含已轉 dataset 的 attrs）、空群組與中繼格式存過但未採用的 `fluxs` 或 integer 留在 companion。保留階層、值、dtype，只有 attrs 時以同路徑 group 保存，不重複 data；runtime 不讀。沒有剩餘原文便不建 companion。正式檔與 companion 一起預檢目的，各自準備、驗 hash 與發布。重跑用 v3 reader 驗準備好的正式檔，拒絕發布舊 v2 準備檔，不自動修復。

## Native 歷史證據

| 歷史證據 | Native owner 表示 |
| --- | --- |
| Tag、`cfg_type` | 兩者一同選歷史宣告，目的 `RunMetadata` 可依 mapping 改 tag，不改歷史證據。 |
| 完整歷史 cfg、`cfg_type`、`schema_version` | `CfgSnapshot(values, cfg_type, schema_version)`；不以現行預設補值。 |
| Labber log、輸出變數、軸和訊號 | `LegacyVariableSchema` 宣告變數、名稱、單位與 dtype，不釘長度。 |
| 開始／結束時間、完成狀態 | `RunMetadata`；缺開始時間時固定 `started_at=None`、`finished_at=None`、`completion=unknown`，原值保留於 evidence。明示開始時間有效時保留可證實的時間與完成狀態，缺狀態仍為 unknown。 |
| Entry identity、point、roles | `RunSnapshot`；無 point 證據時為 None，歷史名稱及 description 留 evidence。 |
| 軟體、主機、SoC | `SoftwareProvenance`；未知為 None 或空 mapping。 |
| Labber `Instrument config` | `device_snapshot`；不能表示時為 None 並報 pending，量測資料仍可轉換。 |
| 原 Labber 新位置 | Migration report／manifest，原 comment、tags、project、user、creation_time 留在 Labber，不移入 `RunMetadata`。 |

- `LegacyRunEvidence` 提供歷史事實；`MigrationMapping.data_schemas` 提供獨立的 disk schema。兩者不取代。具標記的 Labber 依變數身分配對，未標記按 schema 順序對 root、`Log_2` 等。軸從內到外宣告，反序的實讀軸長須符合訊號 shape。見 [`load_legacy_labber_payload`](../legacy_labber.py)。[`declare_migration_experiment`](../experiment_declaration.py) 預設從離線 Native 宣告的全部變數取得舊 Labber schema。兩種版面不同時明列 `schemas`。例如 [MIST gain](../migration_experiments.py) 固定 `mist/gain / PowerDepCfg` 的歷史單 log。新 Labber 匯出選集不是舊輸入證據。必填與可選變數見[離線資料型別](../native.py)。
- Callback 依 `(source tag, cfg_type)` 驗 cfg 並投影資料，再分配 Run ID；保留原 Labber 與未更動陣列。缺身分、schema 不符、typed cfg 無效或投影拒絕只列 pending，不退回 tag-only。兩個共用 tag 歷史身分例外：`singleshot/t1/t1_with_tone_sweep / T1WithToneSweepCfg` 與 `twotone/ge/zigzag_scan / ZigZagScanCfg` 無法確定當次掃描軸，只報 `preserved`，不分配 Native ID 或寫 ledger。現行 profile 不續跑舊分配。
- 缺 ID 時用 entry 的 [`new_run_id`](../../lib/zcu_tools/resources/entry/save_layout.py) 分配，報「遷移賦值」，不當成量測時間。非法非空 ID 或時間不當成缺失。持久化分配即固定來源、hash、ID、輸出時間及完整 evidence；重跑不再分配。Legacy evidence 1.x 的參數、來源及 clone shape 見 [`LegacyParameterSnapshot` 等歷史型別](models.py)，完整原文留 manifest，不投影到 Native。
- 歷史參數的來源事件 ID 原樣保留在 manifest。依 [ADR-0091〈Ledger 只作紀錄〉](../../docs/adr/0091-records-ledger.md#ledger-只作紀錄)，預覽和正式轉換都不查目的 entry 的 ledger 來決定能否遷移，也不補造事件。
- 發布前先以 experiment 的型別建立 metadata，再編成 JSON。已準備或已發布的檔案按同一套 hash 與 ownership 規則復原。
- `SaveLayout` 用 experiment（`/` 轉 `_`）與完整 run ID 組目的，Load 不從目錄名補身分。所有 Labber 原檔都走同一保全路徑。可轉者先發布並驗證 Native，再複製原檔、核 hash 並刪除該來源。未能轉換者先發布 byte-identical copy，留待整樹清理；只固定 bytes 與目的 ownership，尚未分配 Native 時仍可補 evidence。已記 `source_removed` 的來源只驗目的 hash，舊路徑重用不改 run 或刪新檔。

## 備份與初始化

整樹備份根預設在 checkout 旁的 `<checkout-name>-backup/`。新舊可共用 result／Database root，但新 entry 與兩棵舊來源樹不能互相包含。備份不得位於 checkout 內、包住來源或與目的重疊；來源非一般檔案、來源或備份路徑有 symlink 時拒絕。備份先鏡像完整 `result/<chip>/<qubit>/` 和 `Database/<chip>/<qubit>/`，含空目錄。重用前比對完整清單及 bytes。相同者略過、缺項補齊；多項、不同內容或型別都拒絕。只核本次 chip／qubit，不要求其他鏡像固定。

`migration-records/<chip>/<qubit>/` 放 `result.sha256`、`Database.sha256` 兩份 typed JSON 清單、初始化 ownership 和固定日期的報告。初始化先固定來源清單、request identity、宣告、mapping 版本、global 建立時間、報告日期與路徑，以及本次 `migration_id`。Token 屬於本次操作，用於命名暫存，不是 entry 身分。未由初始化紀錄或 manifest 認領的 Result 和 Database 目的均須不存在；這是遷移的安全檢查，不是一般 entry 開啟條件。舊 entry_id ownership 不自動轉換，缺文件 baseline 也不認領。舊備份版面不自動搬移。

初始化在 Result root 的紀錄指名暫存目錄建 entry，準備好清單後才 rename；Database 首次需要發布資料時才建。中斷重跑先比 owner 驗證的 YAML、unknown raw、其他檔案 hash 和目錄清單。只可清除紀錄指名且尚未準備的暫存。步驟、備份／報告選項與位置見 [CLI 指南〈正式執行與備份〉](../../docs/storage-migration.md#正式執行與備份)與[〈來源清理與後續使用〉](../../docs/storage-migration.md#來源清理與後續使用)。

## Publication、重跑與清理

Parameters 和 data 可分開跑；第二部分用同一宣告換 part 即續接同一 manifest，不必另加 `--resume`。核對 request、mapping 版本、已固定 run evidence、備份與所有受管目的後，才能續接或判定已完成。相同文件的 owner typed 值與 unknown raw 相同即可，排版不是差異；binary／JSONL 比已驗 SHA256。文件發布先固定 prepared 狀態、預期值及前值，再替換；重跑只接受預期值，或尚在 prepared 的前值。Point 先準備完整暫存 inventory 再 rename，重跑不重生 `created_at`。Manifest 1.0 的 `"setup"`／`"point"` 依文件路徑分類，不依 `ParameterView` 型別。Report 和 manifest 保留同 major 不認識的欄位，不從舊 raw 補回已移除的已知欄位。

完成後重跑只比既有產物。不重跑 Labber parser 或離線讀回驗證。首次發布歷史 Run 後才依離線宣告讀回，再驗 hash 並記 `native_validated`。相同項目回傳 `skipped` 快照，不重寫 manifest、目的或原報告。合法人工修改也是差異；`MigrationInputError.differences` 定位來源、目的及預期與實際，CLI exit 2。

兩部分及所有 publication 完成，無暫待 point files 或 failure 時，才可清理本次兩棵來源。永久 pending 的定位改指備份。工具重驗備份及完整來源，新增、變更或非工具搬移造成的缺檔都阻擋清理。先持久化 `cleaning`，逐檔驗 hash 再刪除，移除空目錄。中斷後只收尾；已核實刪除的檔案可缺席。完成後放回和原 baseline 相同的來源時保留，不刪第二次。Dry-run 只讀與驗證，不寫入、移動或清理。本套件不提供掉電交易或並行 writer 協調。
