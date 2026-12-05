# `migrations.storage_migration` 離線遷移

**Last updated:** 2026-11-17，global 名稱與持久格式 token

**讀者：** framework-dev、agent。維護離線遷移的來源 mapping、owner 接縫與可續跑 publication。

本 package 組合 legacy result／Database 與新參數條目。正常 runtime loader 不使用它。公開入口是 `migrate_storage` 與 `load_run_evidence`，型別從 package root 匯入。同來源、同宣告可直接重跑，不需 `--resume`。中斷補缺，完成後重驗全部目的；相同者 skipped，不同者 typed differences，CLI exit 2。診斷不修改受檢檔、manifest 或原報告。來源缺席時以已驗 backup／manifest 取證；相同 baseline 放回的來源保留，不再清理第二次。舊 manifest 缺文件 baseline 時不認領目前目的，報「缺比較依據」，需人工比對或在新備份上重新遷移。

## 目錄

- [組合根與依賴](#組合根與依賴)
- [來源檔案與目的](#來源檔案與目的)
- [Global 與 point mapping](#global-與-point-mapping)
- [分析檔 mapping](#分析檔-mapping)
- [Module library mapping](#module-library-mapping)
- [Samples mapping](#samples-mapping)
- [Processed spectrum mapping](#processed-spectrum-mapping)
- [Native 歷史證據](#native-歷史證據)
- [備份與初始化](#備份與初始化)
- [Publication、重跑與清理](#publication重跑與清理)

## 組合根與依賴

- 組合根提供 mapping、entry 的共用 kind 註冊、planning 前的 concrete cfg validation 與發布後的 native validation callback。本 package 使用 experiment 的 metadata 型別與編碼，不 import `zcu_lab` 或舊資源容器。`lib` 不 import `migrations`。

- Parameters 與 data 可分開執行。第二部分改 part 即自動續接同一 manifest，仍可明填 resume，不合併任意既有條目。完成的 global／point 可以獨立編輯，但之後重跑遷移會列出與 baseline 的差異，不恢復舊值。

## 來源檔案與目的

所有路徑都相對於本次舊 qubit 或新 entry 根。Q、R、J 代表 mapping 明示的新 component，不從檔名猜元件。完整宣告見 [storage_mapping.py](../storage_mapping.py) 與 [migration_experiments.py](../migration_experiments.py)。

| 舊來源 | 新目的 |
| --- | --- |
| 根 `meta_info.json` | `parameters.yaml` 的正式欄位與 `general.ext` |
| 根 `params.json` 的 fit | entry 的 `predictors/<Q>.json`、`dispersive/<Q>.json`、`t1_curve/<Q>.json` |
| `params.json` 未轉 leaf | global 的 `components.<Q>.ext.legacy_params`，完整來源留外部備份 |
| 根 `module_cfg.yaml` | entry 的 global library `library.yaml` |
| `exps/<sub>/` 或舊直屬 child 的 meta／library | `points/<sub>/parameters.yaml`、`points/<sub>/library.yaml` |
| `exps/<sub>/image/*.png` | `points/<sub>/figures/<原檔名>` |
| exps 外的 `image/` | entry 的 `figures/<來源相對路徑>` |
| `samples.csv` | `records/components/<Q>.jsonl`；有待轉列時另保全完整 `samples.csv` |
| `data/fluxdep/spectrums.hdf5` | 同相對位置的正式檔，未轉原文另存 `spectrums.legacy.hdf5` |
| Database 的 Labber 檔 | `Labber/<來源相對路徑>`；可轉者另產 `runs/<experiment>_<run_id>/data.h5` |
| 其他未支援 result／Database 檔 | 對應新根的原相對路徑；point 附屬檔留在該 point |

- `exps/<sub>/` 與舊直屬 child 都轉成同名 point，沿用 parameters mapping 與 pending 規則。兩種來源同名就拒絕，報告列出兩個來源，不合併或覆寫。

- `exps/<sub>/image/*.png` 經 copy、hash、manifest 與 resume 發布到 `result/<entry>/points/<sub>/figures/<原檔名>`。其他 exps 附屬未支援檔保留在該 point 的來源相對位置。Data-only 不建立缺少的 point，所有附屬檔都列為 located pending；parameters 建 point 後可 resume data 完成發布。`exps` 外的 `image/` 檔案仍發布到 entry 的 `figures/<來源相對路徑>`。

- 其他未支援 result 檔，包括 `autofluxdep_runs/**`，保留在 `result/<entry>/<來源相對路徑>`。未支援 Database 檔保留在 `Database/<entry>/<來源相對路徑>`。原樣保全保持檔名、bytes 與 SHA256，報告只標 `preserved`，不宣稱已轉格式或可供 native／分析 owner 解析。沒有額外轉換目標的未知檔完成保全後，不另列永久 pending。

- `preservation.py` 在首次備份及 entry 建立前預檢所有原樣目的，resume 在 checkpoint／report 寫入前再檢查。新格式保留檔／目錄、來源路由互撞、目的既有檔及祖先／後代佔用都會列出來源與目的並停止。不覆寫、不改名、不認領任意既有檔。只有同 manifest 的發布且 hash 一致才可重用；prepared publication 的既有復原協定不變。

## Global 與 point mapping

### 完整 batch 與目前 schema 驗證

`MigrationMapping.parameter_transform` 是可選的純 `ParameterUpgradeDocument → ParameterUpgradeDocument` callback。`prepare_parameter_batch` 先將 seed 或整組 values 疊到完整 raw 文件，再呼叫轉換，最後以共用的 `ParameterDocument.model_validate` 驗證，才建立 `EditView`。來源欄位可以不屬於目前 component schema，不需要讓 reader 接受歷史格式。Batch projection 保留 unset 與顯式 null 的區別，不把未填的 optional 欄位變成 null，也不丟掉明填 null。Seed 在 `_seed_components` 與 dry-run global 共用此接縫，value group 在 `_flux_units._stage_group` 共用它。Seed 失敗停止；group 失敗按既有 pending 規則保留原文，不提交該組。

Callback 的 `ParameterUpgradeDocument.notes` 是不寫入 YAML 的操作提醒。`prepare_parameter_batch` 回傳 `PreparedParameterBatch(document, notes)`，seed 與 value-group caller 將成功批次的 notes 附上實際 global／point 目的路徑，去除同位置的重複訊息，存入 `MigrationReport.notes`。Dry-run 與正式報告使用同一路徑。Migration owner 不解析訊息中的實驗欄位。

Shipped `storage_mapping` 在 callback 執行時才載入 lab 的 `convert_storage_flux_batch`。它與長期 v1→v2→v3 升級鏈共用 lab 的純轉換。框架測試替換 callback，僅使用合成同版 schema，不依賴 lab。Mapping revision 同時變更，避免舊 manifest 認領不同轉換規則。

Runtime 與 callback 產物都是 v3，不新增 reader compatibility。下表舊 flux logical paths 是組裝 batch 的歷史輸入，轉換後保存 qubit `{offset, period}`，不發布舊版文件。

Storage 每批與最終的 `flux_dev` 都只保留明示來源，包含完整 overlay 中有效的 global／mapping 繼承來源，否則留空。不從單位、live device 或校準 entry 猜來源。缺名 local／coil 分別保留 `period.unnamed_device`／`period.unnamed_coil`，不因此列 pending。Diagnostics 逐實際目的位置提醒改名。原資料明示的 `unnamed_*` 仍照明示處理。

Offset 每批依 v1 結構角色重算，自己的線優先，其次唯一 coil，否則 null。若經 v2 再升 v3，也由 v1 結構角色提供主線身分，不靠佔位名稱。Coil 在 v2 中立化為 integer 0、half = period／2，只保留 signed period，原 half／int 進報告。不新增 finalizer 或 provenance API。

完整有效且明示來源的 point 校準取代繼承 offset 與該儀器 period，其他 periods 保留。先驗整批，同批撞鍵、partial、非法名稱、數值與 spacing 仍拒絕。框架只呈現 callback 的中立 diagnostics，不解讀 lab flux 欄位。操作見 [flux 升級指南](../../docs/flux-migration.md)。

### Meta 欄位對照

頻率為 MHz，時間為 us。磁通數字由下列單位證據規則約束，component 寫入不換算。

| 舊 key | 新 logical path |
| --- | --- |
| `q_f`、`qf_w`、`t1`、`t2r`、`t2e` | `Q.freq`、`Q.kappa`、`Q.t1`、`Q.t2r`、`Q.t2e` |
| `r_f`、`rf_w` | `R.freq`、`R.kappa` |
| `qub_0_1_ch`；缺時用 `qub_ch` | `Q.wiring.ch` |
| `lo_flux_ch`、`res_ch`、`ro_ch` | `Q.wiring.lo_flux_ch`、`R.wiring.ch`、`R.wiring.ro_ch` |
| `flux_unit`、`cur_A` | `general.ext.flux_unit`、`general.ext.flux_value` |
| `flx_half`、`flx_int`、`flx_period` | `Q.flux_half`、`Q.flux_int`、`Q.flux_period` |
| `local_flux_unit`、`jpa_flux_unit`、`best_jpa_flux` | `Q.flux_unit`、`J.flux_unit`、`J.flux` |
| `t1err`、`t2r_err`、`t2e_err` | `metadata[Q.t1 / Q.t2r / Q.t2e].stderr` |
| `pi_gain`、`pi_len`、`pi2_gain`、`pi2_len` | 與本 context 的明示 library candidate 比對，同值去重，否則 `Q.ext.<原key>` |

- Meta 未映射 key 以原名原值留在該 global／point 的 `general.ext` 根層，報告標 `action="preserved"`，不列 pending。來源 key 若是 `legacy_meta_info` 或 `legacy_module_cfg`，則存在 `general.ext.legacy_meta_info` 的同名 key，不覆寫保留容器。未知原 key 若撞本 context 成功寫入的正式 ext 目的，正式值不被覆寫；不同值原文放 `legacy_meta_info[原key]`，同值則去重並報正式目的，不按無關值去重。Point 從 global 繼承的成功正式 ext 目的也受保護，撞名原文存在該 point 的 legacy 容器，或按對應繼承目的去重。判斷依據是已成功的正式 projection 報告，不是任意 ext 現值；point 明示正式來源的同檔優先及分組清除不變。保留 rows 逐項記錄 literal `source_keys`／`destination_keys`、實際 YAML 檔與 `new_path=None`。Dry-run 規劃同一位置但不寫入，manifest／resume 保留 typed rows，完成後合法編輯也會產生 typed 差異，既有內容不動。

- 被阻擋的磁通組與 owner 不接受的 `local_flux_unit` 仍列轉換 pending，實際來源 key/value 存在 `general.ext.legacy_meta_info`。原文取 source JSON，不採單位解析後的 null，也不保存合成的 evidence key。`_REMOVED` 表中的八鍵不再一律丟棄。只有同 context 的對應正式來源成功寫入且同值時才去重，報告標 `remove` 並指出正式檔案與欄位。目前有明確對應的舊別名是 `readout_f` → `R1.freq`、`flx_bias` → `Q1.ext.flux_bias`；不同值、正式來源未成功寫入或沒有可靠對應時保留原文，不因其他欄位數字相同而去重。

- `qub_ch` 只在同檔沒有 `qub_0_1_ch` 時映射 `Q.wiring.ch`。兩者都有時正式 wiring 採 `qub_0_1_ch`，落選的 `qub_ch` 不同值就留 `general.ext.legacy_meta_info`，同值才按正式 wiring 去重並報告。Pi 脈衝 scalar 只與宣告的同 context library candidate leaf 經 owner lookup 比較，不採 active slot。只有同值才去重，報告指向實際 library 檔與 literal leaf，且不列 pending。不同值、candidate 缺席或無法求值時，按原 key 保存到 `component.ext`。Dry-run 與正式發布共用本 context 的 owner snapshot，point 不借 global library 認領。已轉換的 params 不再複製成 entry 層 `params.json`；原文仍完整留在外部備份。

- Component 的 global 磁通組包含 `cur_A`、`flx_half/period/int`、`flux_bias`，單位寫 `general.ext.flux_unit`。來源順序是同檔 `flux_unit`、根 meta_info 同 key、params 根 `flux_unit`、operator assumption。JPA 組只採 `jpa_flux_unit`，依同檔、根 meta_info、獨立 `assume_jpa_flux_unit` 順序。JPA 假設只接受 A/V，未提供就保持 pending，不借 qubit params 或 global 假設。CLI 的兩組假設各自明填，報告分別標「假設單位」。報告寫實際來源檔。根 meta_info 與 params 同層明示單位衝突時，整組 pending，不用假設解衝突。

- Point 自己明示的單位優先。單位改變時，移除未被 point 覆寫的同組 global 繼承數值及其 metadata。Nullable typed 值設 null，ext 值從 mapping 移除，metadata 依 owner 契約清為空。候選值先過 owner 驗證，再與新單位同筆 edit 提交。其他組不變。`local_flux_unit` 只照抄到 `Q.flux_unit`，不作任何數值證據或清除依據。Owner 不接受來源單位時，該組 pending，不換算。

## 分析檔 mapping

### 分析檔欄位對照

Dispersive JSON 經 [resources owner](../../lib/zcu_tools/resources/README.md) 驗證、寫入及讀回。T1 JSON 由本 package 的 `t1_curve_file.py` 保留原有 codec，runtime 不讀寫。

| 舊值 | 正式欄位或處理 |
| --- | --- |
| `fluxdep_fit.params.EJ/EC/EL` | predictor `model=fluxonium`、`params.EJ/EC/EL`，GHz |
| `fluxdep_fit.flux_half/flux_period/flux_bias` | 由 predictor upgrade owner 轉為 v2 frame，保留 signed period；缺證據則 pending，不補零 |
| `fluxdep_fit.flux_int` | alignment 原文留 `legacy_params` |
| 更早根 `params.EJ/EC/EL`、`half flux`、`period`、`flux_bias` | predictor energies 與 v2 frame，沿相同完整仿射證據規則 |
| `dispersive.g/bare_rf` | dispersive 同名 params，GHz |
| `fluxdep_fit.plot_transitions` 或舊 `allows` | dispersive `params.plot_transitions`，原 annotations 保真 |
| `t1_curve_fit` 的 fit 欄位 | T1 params，保留 active／null／缺項差異 |
| 各 section `timestamp` | 該分析檔 `source.created_at`，僅接受下列含時區形式 |

T1 的 fit 欄位包括 `params`、`stderr`、`bounds`、`fixed`、`free`、`cost`、`init`、`reduced_chi2`、`success`、`message`、`residual_mode`、`loss`、`max_nfev`。`Temp` 用 K，`Q_cap`、`Q_ind`、`x_qp` 無單位。`params.params` 的 keys 決定 active 參數，其值可為 null。`fixed/free/bounds/stderr/init` 只能引用 active 名稱。

- `params.json` 以本次建立的唯一 qubit component 為對象，找不到唯一對應就整份 pending。Converter 先發布正式分析檔，只把未轉、非法或缺證據的來源值存入 global 的 `component.ext.legacy_params`，再建 points。成功轉換的來源 leaf 不另存 raw 副本，清空的父分支也會移除。已成功轉換的已知空容器不再 raw 雙存，未知原文中的空 object／list 仍保留。Points 繼承完整 YAML，屬於獨立可編輯 context，不在原文去重範圍。根層與各 point 的 meta_info 值優先，params 只補缺；衝突保留 meta_info 值，並報告兩來源與 pending。

- `fluxdep_fit` 寫入 entry 的 `predictors/<component名>.json`，不寫 component fit 欄位，也不複製到 points。Converter 使用 `resources.predictor_file` 的 `PredictorFile`／`PredictorSource` 與 simulate 的 nullable Params。Dry-run 走 owner 的 pure validation，不建立暫存檔。正式寫入先建 parent directory，再由 `save_predictor_file` 執行原子 I/O。未完成的 parameters resume 經 `load_predictor_file` 驗證格式並比較 typed 值，numeric 省略與 null 都表示未知，不按 JSON 排版比較。完整性與物理限制仍交給 build_predictor。

- 舊 EJ/EC/EL fit 寫 `model=fluxonium`，`flux_int` 只作 alignment，不寫 predictor。歷史根層 `params.EJ/EC/EL`、`half flux`、`period`、`flux_bias` 與 section fit 共用 `upgrade_predictor_document`。完整 half／period／bias 才產生 v2 frame，offset 為 `0.5 + (bias-half)/period`；缺項、非法值或零 period 都不發布 predictor，原文保留並列 pending。未記名儀器使用 `unnamed_device`。根層的 name、project、schema 等 metadata 不改名，留在 `legacy_params`。`fluxdep_fit.params` 有 EJ 或 EL 時，extra key 不阻斷已支援參數，extra 原名原值留 ext。只有 EC 加陌生 key 或只有陌生 key 時不建立 predictor，報告標不支援模型並原樣保留，不列 pending。未定義的明示 model 仍 pending，不推論模型。predictor 單位只讀 params 根層或 fit 的明示 `flux_unit`。兩處都沒有時才可用 `assume_flux_unit`，報告標「假設單位」。缺單位或明示 null 沿 upgrade owner 使用 `native`；非空單位字串原樣保存。明示值衝突或格式非法時不發布 predictor，保留原文並列 pending。meta_info 不能作 predictor 單位證據，也不換算數字。`source.run_id` 固定 null；`source.created_at` 由公開 `proven_created_at` 重用 `resources.analysis_source.AnalysisSource` 驗證，只接受有效的 `YYYY-MM-DDTHH:MM[:SS[.ffffff]]` 加 `Z` 或 `±HH:MM`，小數秒為一至六位，接受時保留原文。其他形式或無效日期時間回傳 None，寫 null 並列 pending。Source 的兩個 nullable 欄位仍必須存在；報告保留備份內原文定位。

- `dispersive` 與 `fluxdep_fit.plot_transitions` 經 resources owner 寫入 entry 的 `dispersive/<component名>.json`，`t1_curve_fit` 寫入 `t1_curve/<component名>.json`。只有 transition seed 時也產生 dispersive 檔，不補 g 或 bare_rf。兩檔保留缺項、null 與 active T1 名稱的差異，source 時間只採各自 section 的 timestamp；只有根層 allows 時採根層 timestamp。時間沿用上述窄形式與原文保真規則。無法驗證的內容保持 located pending，未轉原文、未知欄位與未採用的 metadata 留在 global ext 並由 points 繼承。未知欄位不阻斷可支援的正式輸出，也不因保全原文就列 pending。所有重跑都經 owner load 比對固定 baseline 的欄位存在性與內容。完成後的合法編輯也列 typed 差異，不覆寫、不當成相同。Dry-run 列出相同檔案但不寫入。

- 根層舊 shape 與 `fluxdep_fit` 同時存在時，較新的 `fluxdep_fit` 決定 predictor。根層對應同值 leaf 去重，不同值仍留 `legacy_params`，不合併數值或中止整份轉換。根 `allows` 是唯一 transition 來源時，整個原名原值存進 dispersive 的 `params.plot_transitions`，不另留 raw；不把 sample_f 改成 r_f，也不改 transitions／mirror 的內容或宣稱歷史公式等價。同時有 `fluxdep_fit.plot_transitions` 時由後者正式輸出，`allows` 只留下不同或無對應的 leaf。

- `MigrationReport.key_mappings` 用 `action="preserved"` 區分原樣保留與正式轉換，不能只按 reason 文字判斷。Params 的保留 rows 逐項記錄 literal `source_keys` 與 `destination_keys`，`new_file` 指向 global，`new_path=None`。例如原 key `unknown.section` 是一個 segment，不拆成巢狀路徑。`value` rows 的 `source_keys` 只標實際轉進正式檔的來源 subtree，不把 section summary 當整份成功。雙來源比較另有 literal `compared_source_keys` 指向同檔較新來源；同值用 `remove`，不同值用 `preserved` 並列兩來源與值。缺少 ext 能力時仍 pending，不能宣稱已保留。Dry-run 記錄同一份計畫但不寫入；manifest、累積 report 與 resume 保留狀態及定位，完成後的編輯列 typed 差異且不覆寫。

## Module library mapping

- Parameters 將根層與 child point 的 module／waveform 轉成 `cfg_model` 的正式 Spec。根庫透過 `ResultEntry.library()` 提交到 entry 的 `library.yaml`，slots 寫 global。Point 庫透過 `library(point=label)` 提交，slots 寫 point。Mapping 明示來源 family 與 canonical key，typed reference remap 由 `cfg_model` 擁有。Slots 依 mapping 次序選第一個成功發布的 Spec，支援候選缺必要欄位、含無法求值的已知 expression 或缺 child mapping 時才列 located pending，原文也保留在該 context。沒有成功 module Spec 的合法空庫不建立引用。新 point 先以 `new_point(mode="empty")` 建立，再經 entry owner 的 `initialize_point_parameters` 複製 global 參數，並經 library owner 的 `create_empty_library` 在尚未 prepared 的自有 staging 建立空庫。Point 不複製 global library 或 aliases，空庫仍納入原有 baseline 與完整 inventory。未完成的 parameters 遷移會清除 point 中無法由該 point 自己的 library 解析的繼承 slots。有效引用保持原值，成功的 child module 再依 mapping 覆寫。完成後 resume 比較使用者編輯，差異非零且不改內容。

- Module 歷史轉換只在離線 `_legacy_modules.py`。完整的舊 pulse shape 缺 type 時依歷史 `Pulse.auto_fill` 補 `pulse`，不按名稱推論；phase、pre_delay、post_delay 的歷史預設為 0.0。舊 `base` 的 pulse_cfg.ch 改為 gen_ch，ro_cfg 的 ro_ch／ro_length／trig_offset 平鋪到 `readout/pulse`。ro_freq 缺席或等於 pulse_cfg.freq 時共用 freq；不同時不建立該條 Spec，整條原文保全，pending 報兩頻。舊 `bath` 改為 `reset/bath`，三個具名子 pulse 各自重建。Module 描述從 `desc` 搬到 `metadata.desc`，與現行 Library 相同。若已有 `metadata.desc`，該條目列 pending，原文照常保全。其他已知值如 `mixer_freq` 照轉。

- `cfg_model` 的純 partition 介面分離未知欄位，輸出仍走 strict Spec 驗證與 typed reference remap。成功 Spec 照常發布，只有未表達欄位樹寫到該 context 的 `general.ext.legacy_module_cfg[原section][原name]`。整體未知 family、無 mapping 條目及未知 section 才保全完整原文，不另列 pending。已轉 leaf 不存 raw 副本，空的已轉分支移除。保全 rows 用 `action="preserved"`、literal source_keys／destination_keys、global 或 point 的 new_file 與 new_path=None 記錄，不靠 reason 文字分類。Dry-run 驗證同一份計畫，不寫 entry 或備份。Arb asset key 保持原值，不搬 asset，也不保證全部模組已可 materialize。

- Library dry-run 驗證隔離候選，不取得目的 handle。其 report rows 保留 canonical `new_path`，`new_file=None` 本身不表示 pending。正常提交前 manifest 固定 owner 寫好的 staging artifact 與 typed baseline，resume 核對完成的 library 而不重做。Library 排版差異不算內容變動。

## Samples mapping

- Parameters 將根 `samples.csv` 交給 `sample_csv.plan_sample_csv`。唯一 qubit component 決定 `ResultEntry.records(component)`，找不到唯一元件就 located pending。Legacy CSV 的 `sample_value_column` 與 `sample_source_unit` 必須獨立宣告，不能借 `assume_flux_unit`。合法列寫入同目錄 temp JSONL，再走 manifest 的 samples publication、hash 與 prepared/published resume；不直接對既有目的地 append。無法轉換的列依 owner plan 的來源路徑、資料列號與原因 pending，並經 copy publication 另留完整原 CSV 到 `result/<entry>/samples.csv`。沒有合法列就不建 JSONL。

- CSV 未知欄位保留原名原字串，空字串不改成 null。一般欄位留在 JSONL 根層，碰 producer metadata、canonical 量測名稱及 `legacy_fields` 的欄位放進 `legacy_fields` mapping。`MigrationReport.preserved_sample_fields` 記錄來源檔、資料列、欄名、原值、synthetic run_id、literal 目的 keys 與 JSONL 路徑，不冒充語意已轉換。Dry-run、正式發布與 manifest/resume 共用這份 typed 報告。

- `MigrationReport.declarations` 記錄上述四個 operator 輸入，manifest 保存同一 typed report。Resume 在任何寫入前核對這些宣告，與首次不同就拒絕。已發布 samples 的 hash 改變也拒絕，不覆寫使用者編輯或重複追加。Dry-run 呼叫相同 CSV 規劃與元件驗證，不建 entry、temp、樣本表或備份。

## Processed spectrum mapping

| 舊位置 | 正式位置／公式 |
| --- | --- |
| `mA_c`、`period` | v2 group attrs `offset = 0.5 - mA_c / period`、`period` 原值 |
| 未記錄的儀器身分／單位 | v2 attrs `device=unnamed_device`、`unit=native` |
| `spectrum/mAs`、`points/mAs` | 同 section 的 `dev_values` |
| `spectrum/fpts`、`points/fpts` | 同 section 的 `freqs`，不做 Hz→GHz 換算 |
| section 的 `mAs`、group 的 `mA_c/period` | `fluxs = (mAs - mA_c) / period + 0.5` |
| `spectrum/data` | `spectrum/signals`，device-major 軸向 |
| 字串 group attr `type` | 正式同名 attr，保持原字串 |

- `data/fluxdep/spectrums.hdf5` 是支援的 processed collection，不走 generic raw copy。Legacy 解析只在 `processed_spectrums.py`。正式結果經既有 `analysis.fluxdep.io.dump_spectrums`／`load_spectrums` 寫讀到新 entry 同相對位置，不在 migration 複製 owner layout。`mA_c/period` 透過公開 flux 反解換成 v2 的 offset／period，`mAs/fpts/data` 對應 `dev_values/freqs/signals`。`fluxs=(mAs-mA_c)/period+0.5`，不因數值量級換單位。兩種舊 signal 軸向以非平方 shape 與歷史 processing 規則唯一判定，frequency-major 轉置為 device-major；平方且無版本證據則保留原文並列 located pending。中繼 `flx_half/int/period` 依同一公式轉 v2，已存 `fluxs` 不重算；多餘的原 integer dataset 保留在 companion。Group 名、陣列數值與 dtype 不變，字串 `type` 原樣交給 owner，不推定 OneTone／TwoTone。

- Processed 未轉 datasets／attrs 留在 `data/fluxdep/spectrums.legacy.hdf5`，保留原 hierarchy、值與 dtype。已轉 dataset 只有 attrs 時，在 companion 建同路徑的 metadata-only group，不重存其 data。空的未知 group 也保留。Companion 由 migrations 擁有，runtime 不讀，不是正式 spectrum 格式。`key_mappings` 用 typed `action="preserved"`、literal `source_keys/destination_keys`、`new_path=None` 定位。Attribute row 的 display key 以 `attribute:` 開頭，literal keys 是 object path 加原 attr 名。未知原文不列 pending，真正缺少必要轉換證據才列 pending。正式與 companion 分別走 `spectrums`／`spectrums_legacy` publication，保留 prepared/published、hash 與 resume。Preflight 一次保護兩個目的，拒絕同名來源路由、既有未認領檔或 hash 改變；沒有剩餘原文就不建 companion。Dry-run 只列相同轉換／保留計畫，不寫檔。

## Native 歷史證據

| 歷史證據 | Native owner 表示 |
| --- | --- |
| tag、cfg_type、schema_version | 明示 cfg model 與 disk schema |
| 完整歷史 cfg | `CfgSnapshot(values, cfg_type, schema_version)`，不以目前預設補值 |
| Labber log 與輸出變數的對應、軸與訊號宣告 | `LegacyVariableSchema` 指定輸出變數名及軸、訊號的名稱／單位／dtype，不指定固定 shape |
| 開始／結束時間、完成狀態 | `RunMetadata`，未知規則見下文 |
| entry identity、point、roles | `RunSnapshot`，point 無證據時為 None；歷史名稱與 description 留在 evidence |
| 軟體、主機、SoC | `SoftwareProvenance`，未知為 None 或空 mapping |
| 原 Labber 新位置 | migration report／manifest 的 publication 目的路徑，不進 RunMetadata |
| Labber `Instrument config` | `device_snapshot`，無法表達時 None 並列 pending |

RunMetadata、RunSnapshot 與 SoftwareProvenance 由 [experiment](../../lib/zcu_tools/experiment/README.md) 擁有。遷移先建 typed metadata，再以 `model_dump(mode="json")` 編碼，完成後才發布 native。通用容器格式由 [datafile](../../lib/zcu_tools/datafile/README.md) 擁有。遷移不手造 ledger 事件，Load 由 native metadata 取得身分，不解析目錄名補歷史事實。

- **歷史輸入。** `LegacyRunEvidence` 提供 run 事實；`MigrationMapping.data_schemas` 提供 [`load_legacy_labber_payload`](../legacy_labber.py) 使用的 disk schema。Disk schema、兩個驗證 callbacks 和可選的 `run_payload_projections` 以 `(source tag, cfg_type)` 的明確歷史身分配對。投影只在讀入歷史 payload 時、分配 Run ID 之前執行。它保留原始 Labber group 及未更動的陣列；已 prepared 或 published 的產物按既有 hash 與 ownership 規則復原。缺 cfg identity、無對應 schema、typed-invalid cfg 或投影拒絕來源值時只 pending，不回退 tag-only。`native_tags` 只轉換新 RunMetadata 的 tag，不改歷史 raw 或正常 loader。

  有標記的檔案依檔內明示的變數身分配對。未標記檔按 root、`Log_2` 等 log 順序逐一對應 schema 變數。軸由內到外宣告，reader 將實讀軸長反序後核對訊號 shape。

  [`declare_migration_experiment`](../experiment_declaration.py) 未收到 `schemas` 時，由 `_legacy_schemas` 按 Native spec 的全部變數建立 disk schema；歷史 log 與現行 Native 變數不同時，明列 `schemas`。MIST gain 在 [`migration_experiments.py`](../migration_experiments.py) 以 `_MIST_GAIN_SCHEMA` 固定 `mist/gain / PowerDepCfg` 的歷史單 log。Profile 版號查 [`storage_mapping.py`](../storage_mapping.py) 的 `_KIND_REVISIONS`，另見[遷移總覽的兩種 profile 摘要](../README.md#legacy-resultdatabase--native-storage)。[MIST gain 的等價驗收依據](../../docs/discussions/2026-11-23-mist-legacy-labber-equivalence.md#依據)記錄當時保留版號的依據。

- **只原樣保全的身分。** `singleshot/t1/t1_with_tone_sweep / T1WithToneSweepCfg` 與 `twotone/ge/zigzag_scan / ZigZagScanCfg` 都無法從共用 tag 確定當次掃描軸。保留歷史 evidence 與原始 Labber bytes，回報 `preserved`，不分配 Native Run ID、不新增 Native 檔或 ledger 事件。兩個現行 profile 皆拒絕續跑帶有舊分配的 manifest。
- **現行 Native 驗證。** `declare_migration_experiment` 以目前的 Native spec 驗 cfg，並以 `load_run` 做 typed Native Load。Native 的必填與可選變數規則見 [ADR-0069〈Native 可選變數與 Labber 投影〉](../../docs/adr/0069-experiment-core-and-frontends.md#native-可選變數與-labber-投影)。

- **現行 Labber 輸出。** `GroupedAxesSpec.labber_variables` 只選新匯出的變數，不決定 Native 必填欄位，也不供離線 reader 推導歷史輸入。

- Legacy evidence 1.x 的 params 與來源稽核使用本 package 的 `LegacyParameterSnapshot`、
  `LegacyParameterSource`、`LegacyCloneOrigin`。Wire shape 不變，完整 raw evidence 留在 manifest。
  Converter 產生 Container 3.0 的 docs/metadata snapshot，不把歷史 params 投影到 native。

- Legacy evidence 的 started_at 與 run_id 可缺省或為 null。開始時間無證據時，native 寫 started_at=None、completion=unknown、finished_at=None，即使原 evidence 留有完成狀態或結束時間也不宣稱已知生命週期；完整 raw 留在 manifest。已知開始時間時保留可證實時間與完成狀態，完成狀態缺省為 unknown。

- 明示可信 run_id 須通過 experiment 的公開 `validate_run_id`。缺 ID 時依 entry 的 `new_run_id` 分配，報告標「遷移賦值」。分配時間不是歷史量測時間。Manifest 在 native publication 前固定來源/hash、ID 與輸出分配時間，resume 不重配。非法的非空時間或 ID 仍拒絕，不當成缺失。

- Manifest 保存固定 entry／run 身分、來源 baseline、完整 evidence raw 與逐檔 publication 狀態。持久化 run 分配即固定該來源的完整 evidence，不必等到 native publication；resume 在任何 checkpoint 或 report 寫入前拒絕變更，避免把遷移 ID 改稱歷史 ID。Report 是累積快照。兩者保留同 major 的未知 JSON 欄位。

- Native 路徑由 `SaveLayout` 依 evidence 的 experiment 與完整 run_id 計算為 `Database/<entry>/runs/<experiment>_<run_id>/data.h5`，實驗名中的 `/` 轉 `_`。Dry-run 規劃與 resume 驗證使用同一規則，不解析舊目錄名。

- 原 Labber 的保存路徑記在 migration report／manifest，例如 entry Database 根下的 `Labber/2025/10/scan.hdf5`。原 comment、tags、project、user 與 creation_time 留在保存的 Labber。`Instrument config` 透過本 package 的 `labber_snapshot.py` 轉為 device_snapshot，只用舊檔中的值。不能表示的 snapshot 列 `device snapshot pending`，該 run snapshot 為 None，但量測資料仍轉 native，原設定留在保存的 Labber。

- 所有 Labber 原檔一律保存到 `Database/<entry>/Labber/<來源相對路徑>`，不依 native 轉換成功與否分流。Native publication 與驗證完成後才安全搬移對應原檔，先複製、驗證雜湊，再刪來源。無法轉換者先發布 byte-identical copy；只有支援而缺必要證據的來源列 pending。原樣保全的來源兩部分完成後才隨完整來源清理。Source_removed 只驗證目的 hash，舊位置重用不改既有 run，也不刪新檔。開始時間與 run_id 可以未知。缺 experiment tag、cfg_type、完整歷史 cfg 或必要 mapping，或量測資料未通過 disk schema 與 shape 檢查時，工具不產生 native，不猜名稱或補量測時間。原樣發布只固定來源 bytes/hash 與目的 ownership，不提前凍結外部 run evidence。尚無 native 規劃或 run assignment 時，可在 resume 補足證據；成功後重驗原樣副本，再沿既有 native 驗證與安全搬移協定完成。

## 備份與初始化

- 新 entry 可與舊資料共用 result／Database root，只要目的與本次兩個舊來源樹互不包含。沒有本工具 manifest 或初始化 ownership 的既有 entry 一律拒絕，不因內容看似相同而認領。Report 也不得寫入本次來源樹。

- 正式執行在建立 entry 前完整備份兩棵來源樹。預設根為 `<repo_root.parent>/<repo_root.name>-backup/`，多個 entry 共用這個 repo 外目錄。`backup_parent`／CLI `--backup-parent` 可指定其他外部上層。`repo_root`／`--repo-root` 指定被保護的 checkout，省略時採工具 checkout。來源固定鏡像到 `result/<chip>/<qubit>/` 與 `Database/<chip>/<qubit>/`，包括空目錄。自訂來源根也使用這兩個邏輯鏡像，manifest 保留實際根路徑。允許共用備份根及其他 chip/qubit 資料已存在。本次鏡像已有的檔案與清單必須先與完整來源核對，相同者原檔略過，缺項才補。不同 bytes、額外檔案、目錄型別或不同清單都阻擋寫入，不覆寫。沒有 ownership 的一致備份也能在完整核實後採用。備份不得在 repo 內、包住來源或與目的重疊。備份路徑的 symlink、來源內 symlink 與非一般檔案都會阻擋遷移。

- 本次 hash 清單位於 `migration-records/<chip>/<qubit>/result.sha256` 與 `Database.sha256`。每份為 typed JSON，記錄完整邏輯鏡像相對路徑、逐檔 SHA256 與目錄。自動報告在同目錄的 `migration-report-<UTC-date>.json`，日期在首次執行固定，resume 沿用 manifest 記錄的路徑。明填 `report_path`／`--report` 可選獨立外部檔，但不能寫入備份的 result／Database 鏡像。完成清理後另存一份 `result/<entry>/records/migration-report-<date>.json`，manifest 仍在該 entry 的 `records/migration-state.json`。

- `backup.py` 擁有鏡像位置、完整複製、清單驗證與清理。Manifest 綁定兩份清單的 SHA256 及來源完整 hashes。每次 resume 只驗證本次鏡像，不重做備份，也不要求其他 chip/qubit 的內容固定。已搬移或已清理的來源不必存在。未完成的備份不授權遷移。初始化中斷可用原指令重跑，不要求手動刪 entry 或備份。工具只認領本工具紀錄擁有的 entry，不刪共用根或其他備份。舊每-entry 備份不提供相容讀取或自動搬移。

- `initialization.py` 在首次備份或 entry 寫入前，將 typed ownership 存到 `migration-records/<chip>/<qubit>/migration-initialization.json`。紀錄固定來源完整清單、request identity、宣告、mapping 版本、migration_id 操作 token、global 建立時間與報告日期／路徑，保留未知 wire 欄位。只有這份紀錄或正式 manifest 能認領 entry。migration_id 只屬於一次遷移操作，不用於 entry 歸屬。暫存名稱使用 .migration-operation-<migration_id.hex>。舊 manifest、report 或 initialization 含 entry_id ownership 時，公開操作拒絕並指名檔案，不讀舊值、不轉換、不刪來源或備份。Operator 需用舊版完成，或確認後自行處理。

- 初始化先以 `ResultEntry.create(identity=EntryIdentity(...))` 在 Result root 的已記錄暫存名稱建完整 entry，再只 rename Result 到正式名稱。Database 不建立 staging，也不參與 rename，首次 data publication 才建立所需目錄。遷移仍要求未認領的兩個目的都不存在，這是保護目的資料的 preflight，不是一般 entry create／open 的條件。重跑只可刪紀錄指名且尚未發布的 Result 暫存目錄，不能刪正式 entry。Prepared 狀態保存 owner 產物清單，重跑先用公開 schema 比較 YAML，包含未知原文，再核其他檔案 SHA256 與所有目錄。排版不算差異，既有相同檔案不重寫。Result rename 後中斷時驗證正式目錄，再落正式 manifest。這不提供掉電交易或並行 writer 保證。

- 備份重用項目在 `MigrationReport.skipped` 以 `ExistingItem` 記來源、目的、比較種類與摘要。備份或初始化內容衝突以 `MigrationInputError.differences` 的 `MigrationDifference` 定位來源／目的及預期／實際摘要，既有 CLI 顯示文字並 exit 2，不為診斷改受檢檔案。正式 manifest 也自動辨識續接，所有已發布類型都重驗。相同項目以同一個 ExistingItem 列 skipped；不同項目沿用 MigrationDifference，不另造報告框架。

## Publication、重跑與清理

- Parameters 與 data 都完成、無未完成 publication、無 `point files` 暫待項且無 failure 後才清理。本次舊 `result/<chip>/<qubit>/` 與 `Database/<chip>/<qubit>/` 會刪除。永久 pending 可留下，但報告位置改指向備份。原樣保存的 workflow 與其他未支援檔不是正常 runtime 資料；已轉換的 JSONL samples 與 figures 使用各自的新位置。

- 清理前重驗備份與完整來源清單。來源新增、變更或非工具搬移造成的缺檔會拒絕清理。先持久化 `cleaning`，再逐檔核對 hash、刪檔並移除空目錄。中斷後 resume 只收尾清理，允許已核實刪除的來源檔缺席，不重跑轉換。不承諾並行 writer 或掉電交易；來源有其他 writer 時不得執行。Dry-run 只規劃，連備份目錄與清單都不建立。

文件 baseline 保存 owner normalized 值、unknown raw、來源／目的與 prepared 狀態。Report 與 manifest 的 forward-minor unknown 欄位仍保留，內容值不從舊 raw 合併回已移除的 keys。完成重跑只從既有報告產生新的 skipped 快照，不重寫原 manifest／報告。

`bootstrap.py` 的 `prepare_session` 比對固定身分與 `mapping_version`、重驗備份與文件 baseline，並經 `recovery.py` 的 `validate_owned_state` 核對受管目的的 publication 狀態和 hash。這些核對與 run evidence 驗證都在 `cleanup_phase == "complete"` 提早回傳之前。`converter.py` 的 `migrate_storage` 在同一條件下直接回傳報告，不進 Labber parser 或 typed Native Load。

首次 Native 發布後，`runs.py` 驗目的 hash、讀容器並呼叫 typed Load；成功後再核 hash 並記 `native_validated`。完成重跑核對的是已發布的檔案，不重新產生這筆驗證證據。

`state.py` 集中 report／manifest encoding 與 copy、native、samples、processed spectrums、move 的 publication recovery。`documents.py` 用 owner 在 sibling temp 完成 global／point／library／分析 JSON，固定 typed expected 與 previous 後才發布。參數 handle 共用 `ParameterView`，manifest 格式 1.0 的 `"setup"`／`"point"` DocumentKind 依來源文件路徑分類，不依 view 型別。重跑只接受 expected，或 prepared 階段的 previous，不接受第三值。`points.py` 在 manifest 指名暫存 label，以公開 new_point 建完整 point，固定 baseline 與完整 inventory 後 rename，再以 `parameters(point=label)` 取得正式 bound `ParameterView`。未 prepared 只清工具指名的暫存，prepared 後不重生 created_at。本 package 不提供掉電保證、硬體操作或多程序 writer 協調。

`migrations/migrate_storage.py` 是離線組合根。具體 mapping 與固定 native declarations 位於同目錄上層的 `migrations/storage_mapping.py` 與 `migrations/migration_experiments.py`，沒有動態 discovery 或新 runtime registry。單獨 Parameters 模式不執行 data 搬移；只有同一 manifest 的兩部分都完成才可清理，包含第二部分以 parameters resume 的情況。操作授權、來源保全與 pending／resume 步驟見 [operator CLI 指南](../../docs/storage-migration.md)。
