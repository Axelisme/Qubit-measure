**讀者：** operator、framework-dev、agent。按舊資料的形狀選擇離線工具，預覽轉換並核對來源與目的。

# 離線遷移工具

## 資料狀態 → 工具 → 結果

| 資料狀態 | 工具與操作說明 | 結果 |
| --- | --- | --- |
| 舊 `result/<chip>/<qubit>`／Database | [`migrate_storage`](#legacy-resultdatabase--native-storage) | Native entry、原文保全、整樹備份與 pending 報告。 |
| Native 舊文件檔名 | [`upgrade_parameters.py` 的 filenames 範圍](../docs/parameter-upgrades.md#先改檔名再升級內容) | 備份後改名，檔案 bytes 不變；新舊並存時拒絕。 |
| Native 舊或未標版 component YAML | [Component flux 升級](../docs/flux-migration.md) | 依證據分類，再升為目前 v3；不補 records。 |
| 舊 entry predictor JSON | [參數升級](../docs/parameter-upgrades.md#預覽與套用) | 從 entry 目錄預覽及升級 predictors。 |
| 2.x 的 `library.yaml` | [`upgrade_library`](#library-條目拿掉分組) | 備份後把整個 entry 的 key 改成 `Q1.pi_amp`，升到 3.0；同名時不改檔。 |
| Library 2.x module 的頂層 `desc` | [`migrate_module_desc`](#module-描述--metadata) | 備份後搬到 `metadata.desc`；衝突項不改。 |
| 歷史匯入只用 run ID 命名的目錄 | [Run 目錄改名](../docs/storage-format-history/2026-12-14-legacy-run-names.md#預覽與套用) | 重命名一個 Database entry 下的舊 run；檔案與匯入報告不變。 |
| v2 或未標版 Fluxdep spectrum collection HDF5 | [Spectrum collection 升級](../docs/storage-format-history/fluxdep-spectrums-v3.md#離線升級) | 備份原檔並替換成已驗證的 v3。 |
| 只有平均 IQ 的 `onetone/freq` Native 檔 | [窄掃頻譜離線重分析](#窄掃頻譜離線重分析) | 讀原資料及快照，重做擬合，不轉檔。 |
| 只有平均 IQ 的 `twotone/ge/rabi_gain` Native major 3 檔 | [Amp Rabi mean-only CSV export](#amp-rabi-mean-only-csv-export) | 依原掃描順序另存 gain、平均 I、平均 Q，不轉成新版 Native。 |
| 舊樣本 CSV | [Sample CSV](#sample-csv--jsonl) | 追加 JSONL 樣本歷史，原 CSV 不變。 |
| Container 3.x 舊 Zigzag gain | [Zigzag gain](#舊-zigzag-gain--native) | 另存現行 Load 可讀的 Native 結果；保留舊 cfg，但不能用它重跑。 |
| Record 舊 `dev_value/dev_unit` | [Record device 升級](../docs/record-device-upgrades.md) | 按操作者宣告寫入 `devices.<name>`，不合成 frame 或 component。 |
| Device 改名或改接線 | [人工改名與重校準](../docs/record-device-upgrades.md#改名與改接線) | 更新 component，保留歷史 record 的名稱與 frame。 |

工具不連硬體，不從檔名或欄名猜身分與單位。有預覽就先用預覽；直接追加 sample CSV 的 CLI 沒有 dry-run，請用下方的純規劃介面。

[ADR-0072〈分層〉](../docs/adr/0072-module-boundaries.md#分層)說明為何一次性轉換與舊格式對照留在本目錄、正常 runtime 不留舊資料 fallback。遷移完成後如要退役本目錄，一併清除 `tests/migrations/`、`docs/storage-migration.md` 及相關操作連結，不必改 runtime loader。[ADR-0090〈失敗路徑與遷移邊界〉](../docs/adr/0090-working-document-validation.md#失敗路徑與遷移邊界)區分一次性匯入與長期文件升級。

## Legacy result／Database → native storage

從 [Storage migration CLI 指南](../docs/storage-migration.md)選來源、目的與授權，先用 dry-run 核對，再決定是否正式匯入。正式匯入先備份再發布新 entry，兩部分完成並重驗後才清理舊來源。[來源與目的對照](storage_migration/README.md#來源檔案與目的)說明哪些檔案只原樣保全、哪些缺證據會列 pending。

[Storage migration 規格](storage_migration/README.md)有來源路由、欄位對照、備份、發布及重跑條件。組合根是 [`migrations.migrate_storage`](migrate_storage.py)。[`storage_mapping.py`](storage_mapping.py) 固定 profile 與 mapping revision。

**整樹匯入產生的歷史 Run 是 Native major 3，不能用現行 GUI、Notebook 或 workflow 開啟。** [`migration_experiments.py`](migration_experiments.py) 按來源身分選歷史 Labber 宣告。[離線驗證](experiment_declaration.py)依這些宣告及[歷史 Native 規格](native.py)讀回產物，不從現役實驗的 `RunSpec` 或 Labber 匯出選集推導版面。

離線還原不經過 Native 4 的 `Result.load()`。如果還原出的 Result 有實驗規則，在 [`GroupedAxesSpec`](native.py) 的 `result_validator` 指定對應的驗證方法。不能假設建構時已檢查過。

Mux Ramsey／Echo 依原 Tone 順序將實際 detune 寫入 `docs/run_values`，原 carrier log 仍保全，離線還原的 carrier 取歷史 cfg。沒有實際 detune 的單 qubit Ramsey／Echo 寫 null，不代入名目值。MIST gain 的歷史單 log 與只可原樣保全的身分見 [Native 歷史證據](storage_migration/README.md#native-歷史證據)。[ADR-0063〈設定快照與 Acquired 事實〉](../docs/adr/0063-persistence-ownership.md#設定快照與-acquired-事實)說明哪些歷史值不能補造。

## Library 條目拿掉分組

程式只開 3.0 的 `library.yaml`。先關閉使用這個 entry 的 GUI 和 notebook，再從 checkout 根目錄傳入 entry 目錄預覽：

```bash
uv run --directory . --no-sync -- python -m migrations.upgrade_library /path/to/result/device
```

工具處理 entry 與每個 point 的 `library.yaml` 和 `parameters.yaml`，列出改名的條目、條目之間的引用，以及 module slot 存的 key。Metadata、tone label、arb 資產名稱和參數的 `ext` 不改。核對後加 `--apply`，工具先備份每個檔再替換，備份遵守[資料專案的備份位置規則](../docs/parameter-upgrades.md#備份位置)；自己指定 `--backup-root` 時，用 `*-backup` 名稱才能重跑。分組第一筆條目上方的 YAML 註解不會帶到新檔，備份裡還有。

下列情況會列出位置，整個 entry 都不改：

- **同名。** `Q1.pulses.flat` 和 `Q1.waveforms.flat` 都會變成 `Q1.flat`。用 `--rename Q1.waveforms.flat=Q1.flat_wave` 指定其中一個的新名稱，引用一起改。這個選項可重複，套用到 global 與所有 point。
- **指向不明的 slot。** Slot 寫 `$qubit.readout.pi`，但 library 有另一組的同名條目 `Q1.pulses.pi`。工具不讀 alias 表，無法確定拿掉分組後指的是誰。把 slot 改成寫元件名稱再重跑。
- **舊描述。** Module 還有頂層 `desc`。先做下一節的 metadata 搬移，再升級。

各檔依序替換。中途寫入失敗時，用同一條指令重跑，會接著改剩下的檔。已經是 3.0 的 entry 不改檔。回傳碼見 [`upgrade_library.main`](upgrade_library.py)。格式差異與舊 Run 的處理見[格式歷程](../docs/storage-format-history/2026-12-24-library-names.md)。

## Module 描述 → metadata

這個工具只接受 2.x 檔，要在[升級到 3.0](#library-條目拿掉分組) 之前執行。

從 checkout 根目錄傳入要預覽的 `library.yaml`，可列多份 global 或 point 檔，工具不掃目錄。

```bash
uv run --directory . --no-sync -- python -m migrations.migrate_module_desc /path/to/library.yaml
```

工具列路徑、原值與新位置。它只搬 module 自身與 inline 子 module 的 `desc`，包含 CZ 的兩支 inline pulse。保留 header、波形、其他 metadata 和未改項目的值。有 `metadata.desc` 就保留整項，即使同值或 null；其他項仍可更新。檔內沒有描述可搬時不改檔、不建備份。

核對後加 `--apply`。每檔先備份原 bytes，再原子替換；備份遵守[資料專案的備份位置規則](../docs/parameter-upgrades.md#備份位置)，standalone 來源套用時需指定 `--backup-root`。還原時保留目前檔案副本，再把工具列出的備份還原至原路徑。各檔獨立，後續檔案失敗不回滾先前檔案。回傳碼見 [`migrate_module_desc.main`](migrate_module_desc.py)。

## 舊 Zigzag gain → native

[Zigzag gain 另存指南](zigzag-gain.md)列預覽命令、可接受的 tag／資料／cfg 與另存結果，不修改來源、不覆寫目的。[`migrations.convert_zigzag_gain`](convert_zigzag_gain.py)用 `ZigZagScanGainExp.RUN_SPEC` 產生並驗證 major 4 結果。辨識順序見 [2026-12-02 的裁定](../docs/discussions/2026-12-02-zigzag-gain-offline-cutover.md#結論)。

## 窄掃頻譜離線重分析

新版窄掃的[一般 Load](../zcu_lab/v2/onetone/README.md#freq-的統計與保存)需要逐點總和。歷史 Labber 匯入仍辨認原來的 `data`，但平均無法推回總和，依[歷史證據規則](storage_migration/README.md#native-歷史證據)列 pending，不分配新 Run ID。兩種晶片的 mapping 版本已更新，不沿用舊 manifest 續跑。

從 checkout 根目錄的 Python 環境使用 [`MEAN_SPEC`](onetone_mean.py) 讀取 tag 為 `onetone/freq`、變數為 `data` 的舊 Native 檔。`load_run` 把頻率從 Hz 還原為 MHz，並回傳當時的快照；原始 metadata 留在 `record.metadata`。若只是不相容的 cfg，仍可讀頻率與 IQ；`record.cfg` 是 `None`，載入時會發出 `CfgUnavailableWarning`。錯誤的 tag 或缺失的 `data` 會拒讀，不改用 `signal` 欄。

```python
from pathlib import Path

from migrations.onetone_mean import MEAN_SPEC
from zcu_lab.v2.onetone.freq.core import FreqExp, analyze_mean_spectrum
from migrations.native import load_run
from zcu_tools.plotting.plots import NonPresentingHost, Plots

record, snapshot = load_run(Path("/path/to/old/data.h5"), spec=MEAN_SPEC)
spectrum = record.result
plots = Plots(NonPresentingHost())
try:
    analysis = analyze_mean_spectrum(
        spectrum.freqs, spectrum.signals, FreqExp.Options(), plots=plots
    )
    plots.save("fit", "fit.png", figsize=(12, 9), dpi=150)
finally:
    plots.finish(present=False)
    plots.release()
```

把 options 改為 `FreqExp.Options(fit_mode="Two poles")` 可選雙 pole 擬合。[分析選項](../zcu_lab/v2/onetone/README.md#freq-的-python-分析選項)和一般窄掃分析共用。這個入口只做擬合與繪圖，不改原檔、不發表新 Run，也不產生 shot SEM、J/df 或寫回提案。

## Amp Rabi mean-only CSV export

From the checkout root, pass one historical file and a new CSV path to [`migrations.amp_rabi_csv`](amp_rabi_csv.py):

```bash
uv run --directory . --no-sync -- python -m migrations.amp_rabi_csv /path/to/old/data.h5 /path/to/mean.csv
```

The exporter checks the Native major-3 header and the experiment tag `twotone/ge/rabi_gain`. It accepts only a `data` variable containing complex mean IQ in `a.u.` on a single unitless `Gain` axis. It does not reconstruct the run cfg. Files tagged `TimeDomain/amp_rabi` or containing shot moments are outside this export path.

The CSV has three columns, `gain`, `mean_i`, and `mean_q`, in the stored scan order. The tool leaves the source untouched and refuses an existing output path. It does not produce shot counts, second moments, SEM, or a replacement Native file.

## Sample CSV → JSONL

先用 [`migrations.sample_csv.plan_sample_csv`](sample_csv.py) 讀取並規劃，不開 entry、不寫檔。[`migrate_record_table_v2`](../lib/zcu_tools/resources/record_table/schema.py) 只轉換 DataFrame；本工具另負責讀原始 CSV，保留原字串與來源列位置。它不是 GUI Load 的 fallback。舊格式須明填欄名與 A／mA／V／mV，v2 CSV 自帶 `dev_value`／`dev_unit`。座標驗證及縮放重用樣本表 owner；不合成 `devices`。

| CSV 來源 | JSONL 或報告 |
| --- | --- |
| `dev_value`／`dev_unit` 或明示的舊座標欄與單位 | 正式座標，不從欄名推論。 |
| 已知量測欄，例如 `T1 (us)` | `t1_us`，保留量測單位，空值寫 null。 |
| 未知欄位 | 原名、原字串，含空字串；撞 canonical 或 producer 名稱時寫入 `legacy_fields`。例如原欄 `t1_us` 不覆寫從 `T1 (us)` 轉出的值。 |
| 無效座標、量測值或缺單位 | 不追加該列，報告來源與原因。 |

追加用同一檔的 `convert_sample_csv` 或以下 CLI。它寫入已開啟條目的 `records/components/<component>.jsonl`，不改來源 CSV。

```bash
uv run --directory . --no-sync -- python -m migrations old.csv \
  --result-root /path/to/result --database-root /path/to/Database \
  --entry example --component Q1 \
  --dev-value-column "calibrated mA" --source-unit mA
```

合成 key 為 `legacy-<Path.stem>-<資料列號>`，資料列從 1 起算，不含表頭。重複 stem 在寫入前拒絕。重跑時同 key 同內容就略過並沿用 `at`；有差異整批先拒絕，不追加。這不是一般歷史合併，也不提供交易回滾或並行 writer 保證。`preserved_fields` 除來源值外還列 literal JSON 目的 keys，`extra.with.dot` 是一個 key，不拆層。CLI 在 stdout 印 JSON 報告；衝突在 stderr 列差異並 exit 2，有 pending 時 exit 1，全部轉換或略過時 exit 0。其餘 I/O 和設定錯誤由 [CLI](__main__.py) 直接回報。
