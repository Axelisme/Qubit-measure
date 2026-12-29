# Fluxdep spectrums v3

> 本頁的 `migrations` 指令屬於歷史版本 `c8cde6520`，只在隔離 checkout 對資料副本執行。

**讀者：** operator、framework-dev。辨識 Fluxdep 分析工作檔，核對可交換的資料與舊檔升級規則。

## 管轄與識別

HDF5 根 attrs 為 `format=zcu.fluxdep-spectrums`、`version=3`。工作檔收錄譜及已發布的分析狀態，不是量測的 native `data.h5`。Notebook 和 GUI 共用 [`resources.fluxdep_session_file`](../../lib/zcu_tools/resources/fluxdep_session_file.py)。開檔只讀工作檔，不存取原始譜或搜尋資料庫。缺少必要群組的檔案不是空工作；未存任何譜的有效工作仍須有 `spectrums/`。

## 每張譜

`spectrums/` 下的譜群組按存檔順序編號，例如 `00_R38`、`01_R38`。若來源檔名為 `data.h5`，編號後用上一層目錄名；其餘用檔名。編號保持相同寬度。`source` attr 保存完整身分，群組名只是供人辨識。讀回的 mapping 依編號排序，以 `source` 為 key。

| 位置 | 內容 |
| --- | --- |
| 譜群組 attrs | `source`、`spec_type`（`OneTone`／`TwoTone`）、`device`、`flux_jump`。跳變指向與前一張譜的分界，不代表已對齊。 |
| `spectrum/` | `dev_values` 和 `freqs_ghz` 是一維座標，各自有 `unit` attr。`signals` 是複數陣列，依序為儀器值和頻率。存檔不排序、不補測或過濾訊號。 |
| `alignment/` | `half`、`integer` 是原生單位線位置，`period` 是帶號且非零的每 Φ0 掃描儀器跨度。`unit` 對應掃描軸，選填 `source` 引用同份工作中獨立對齊的譜。 |
| `points/` | 已發布點的 `dev_values` 和 `freqs_ghz`。缺群組代表未採點，兩個長度為零的陣列代表已採點但零點。不存可由對齊重算的 flux。 |
| `device_snapshot/` | 各儀器一個 scalar dataset，attrs `device`、`unit` 記錄原名及單位。缺群組代表未記錄，空群組代表記錄中沒有數值儀器。 |
| `onetone/` | 門檻 `threshold` attr 與掃描軸索引 `peak_indices` dataset。 |
| `twotone/` | `mask` 是原生譜格點的 J3 布林選區。`signal/`、`source1/`、`source2/`、`source2/peaks/` 與 `merge/` 保存具名偵測參數。缺少選填參數 attr 時，讀為 `None`。 |
| `region_mask` | 與原生譜格點同形狀的 J6 布林選區。True 保留該格，與 J3 選區分開。 |

`spectrum/` 與譜群組的 `source`、`spec_type`、`device` 是必填項。其餘分析群組均可省略。只有 `points/` 不代表已對齊。

## 整份工作的分析內容

- `selection/search_points/` 保存成對的 `fluxs`、`freqs_ghz`。點雲是實際送進 Search 的座標，沒有折回一個 flux 週期，也不依現在的選區重算。
- `search_settings/` 保存 `database` 路徑、GHz 的 `r_f` 和 `sample_f`（若有填）、`bounds/` 下的 EJ／EC／EL 各自上下限，以及 `transitions/` 下每種躍遷的整數能級對。可以先存設定再 Search。
- `fit/` 保存 GHz 的 `EJ`、`EC`、`EL`。有 Search 點數時，`fit/explained/` 的整數 attrs `points`、`total` 分別保存解釋點數與全部輸入點數。`per_transition/` 按搜尋的順序保存每條線，每列用 attrs `transition`、`points` 記錄名稱與整數點數，保留 0 點列及同名列。已保存的 fit 可以來自先前的輸入，不因目前設定或選區不同而丟棄。

不存 Undo、目前頁面、縮放、筆刷工具或程序版本。檔案不含逐點搜尋歸屬、第二名、逐候選診斷或已移除的背景譜；要看完整診斷，需再 Search。

## 寫入與升級

Save 預設拒絕已存在的目的路徑。指定 `replace=True` 才用同目錄暫存檔原子替換；寫入失敗不修改原檔。單檔發佈不提供跨檔交易或掉電恢復。預設的無覆寫發佈需要檔案系統支援 hard link。

同版舊檔的 `selection/` 若有 `min_distance` attr，開檔時忽略，不轉換遮罩或改寫原檔。Filter 依各譜的 `region_mask` 保留點，原先只因距離被排除的點會重新出現。同版舊檔 `fit/` 的 `best_distance` attr 與 `quality/` 也直接忽略，保留 EJ、EC、EL，不從殘差推算解釋點數。再次存檔不寫這三個舊欄位，版本仍是 v3。

### 離線升級

GUI 和 Notebook 只讀 v3。要開啟 [v2](fluxdep-spectrums-v2.md) 或未標版的舊 checkpoint，先關閉正在寫入來源檔的程式，再從 checkout 執行：

```bash
uv run --directory . --no-sync -- python -m migrations.upgrade_spectrums /path/spectrums.hdf5
uv run --directory . --no-sync -- python -m migrations.upgrade_spectrums /path/spectrums.hdf5 --apply --backup-root /archive
```

第一行只預覽，不寫檔。確認轉出的譜身分、種類、儀器和校準後再執行第二行。工具先驗證 v3 候選檔，再以 UUID `.bak` 備份原檔 bytes，最後原子替換原路徑。有 `result/` 或 `Database/` 專案根時，預設備份到專案旁的 `<專案根>-backup/`，並鏡像相對路徑。其他來源必須指定 `--backup-root`。詳見[備份位置](../parameter-upgrades.md#備份位置)。

有效 v3 直接跳過，不另備份。遇到壞檔或不支援的版本不替換原檔，其餘指定檔案仍會處理。有任何拒絕時回傳 1，否則回傳 0。要還原時，先停止使用該檔，再把報告中的 `.bak` 複製回原路徑。

舊群組名成為 `source`，不猜原始路徑。工具保存原生掃描值、GHz 頻率、訊號、已發布的原生點及能辨識的 metadata。v2 用 `offset` 和帶號 `period` 還原半磁通與整數磁通兩條線，也保留儀器、單位和 snapshot。未標版沿用 `flux_half`、`flux_period` 與 `unnamed_device/native` 的解讀，整數線取 half 減去半個帶號 period。未記譜種類時寫明 `TwoTone`。不複製可由校準重算的 flux 陣列；舊檔沒有的 picker 設定、選區、搜尋與 fit 不補做。舊格式的未轉內容仍在原始備份。

整棵專案另走 [storage migration](../storage-migration.md#processed-spectrum-mapping)。它直接寫 v3，未映射的資料仍放在 companion，不由 Open 讀取。
