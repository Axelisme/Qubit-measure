**讀者：** framework-dev、agent。為分析 app 組裝選填的 global 寫回目標，或讀取使用者選取的原始譜。

# Analysis project

## Quick start

腳本用 [`open_analysis_entry`](#open_analysis_entry) 及 [`ExportTarget`](#exporttarget) 從既有 entry 選寫回元件。已持有 `ResultEntry` 時，可傳 `snapshot(entry.parameters())` 給 [`fluxonium_components`](#fluxonium_components) 列候選。先[註冊 lab components](../../../../../zcu_lab/README.md#lab-組裝與註冊)。只輸出檔案時不必開 entry。

## 選填的寫回目標

[`EntryQubitFields`](export_fields.py) 供兩個 GUI 共用。Entry 路徑指向既有目錄本身；不掃描 Result root，也不建立 entry 或 Database。成功開啟後，Qubit 按 global 文件順序列 fluxonium。有效的 `qubit` alias 只作預選；沒有可用 alias 就由使用者明選。不合法的路徑或沒有候選時，在欄旁說明。兩欄都空白只寫輸出檔；只填一欄會擋下 Export。

[`SavePathField`](export_fields.py) 是兩個 GUI 的輸出欄，起初留空。有值時 Browse 使用欄位展開後的路徑；空白時從程序工作目錄開始，並用 caller 的 `default_name` 預填檔名。共用的 [`default_output_name`](__init__.py) 在來源檔的 stem 後加 suffix；`data.h5` 改取父目錄名，沒有來源就留空。輸出與 Entry 欄都接受 `~`。用輸出的 Browse 選既有檔或連結會要求確認；直接填路徑不另詢問。兩個 core 共用 [`validate_export_destination`](core.py)：父目錄須存在，輸出不能是目錄，也不能直接或透過連結指向所選 entry 的 global 檔。

## 選擇原始光譜

[共用 Source 區](../../widgets/README.md#spectrum-load)負責檔案及資料夾瀏覽。這裡的 [`NativeSpectrumDialog`](#nativespectrumdialog) 加上 native 變數、儀器軸與兩種格式共用的 Device 欄。Native 資訊列列實驗名、point、開始時間；Labber 列軸與單位且可選頻率軸。預覽和載入使用同一組軸角色。各 app 在記憶體各自保存對話框的瀏覽位置，關閉程序不寫入偏好。裝置名稱與單位是否適用由 app 決定：[Fluxdep Load](../fluxdep/README.md#領域邊界不碰-experimentv2) 與 [Dispersive one-tone Load](../dispersive/README.md#以-predictor-投影-one-tone)分別記各自限制。

格式選擇與讀取失敗的回報見 [`datafile.read_spectrum_source`〈Labber〉](../../../datafile/README.md#labber)；分析端用 [J1 的光譜投影](../../../analysis/fluxdep/guide.md#j1-read-and-project-the-spectrum)。[`project_native_spectrum`](../../../analysis/fluxdep/native.py) 說明明選軸的驗證，不從 cfg 或實驗定義推測。`spectrum_display_name` 只截取 POSIX 或 Windows 路徑的「上層目錄/檔名」；純名稱照原文顯示。不更改識別或讀檔。

## 中性模組的依賴

[ADR-0072〈分析 app 的輸出與寫回〉](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的輸出與寫回)界定共用目標及 app 匯出器的分工；[可執行投影](../../../../../docs/adr/0072-module-boundaries.md#可執行投影)列 `analysis-project-core-no-gui` 和 `shared-no-analysis-project` 擋住的匯入。

## Reference

### `fluxonium_components`

[`core.fluxonium_components`](core.py) 從參數文件按原序取 `qubit/fluxonium` 或其斜線分隔的子 kind。不讀 alias、不改文件。

### `open_analysis_entry`

[`open_analysis_entry(path)`](core.py) 開啟指定的既有 `ResultEntry`；目錄須含有效的 `parameters.yaml`。不寫檔。用 [`ResultEntry.parameters()`](../../../resources/entry/result_entry.py) 取 global 參數。路徑與讀取失敗見 docstring。

### `ExportTarget`

[`ExportTarget(entry, component)`](core.py) 接收既有 `ResultEntry` 與明填的 global 元件名稱，不解析 alias。匯出時再從當前 global 驗證元件仍在且 kind 未變；失敗後重新選取元件。

### `NativeSpectrumSelection`

[`NativeSpectrumSelection`](native.py) 明示 native variable 與 device axis。儀器名稱另傳，不從 axis 名推測。

### `DeviceChoices`

[`DeviceChoices`](native_dialog.py) 提供有序的 `names` 與備用的 `default`。開集合先列 `names`，再補 snapshot 中帶有限數值的儀器，去除重複，也接受手打的非空名稱。閉集合按 `names` 順序列兩者的交集；沒有交集便列全部 `names`。即使選單縮小，閉集合仍接受手打的任何 `names` 成員。

### `NativeSpectrumDialog`

[`NativeSpectrumDialog`](native_dialog.py) 接收 caller 提供的 [`DeviceChoices`](#devicechoices) 及 `recorded_device`，不讀 component 或 predictor。每次換檔都重建 Device 選單並重新預選，不保留上一檔手打的名稱。Native 從同一個 `Container` 讀 snapshot，用 [`device.snapshot_numeric_names`](../../../device/README.md#實驗控制與-acquisition-snapshot) 取候選，不驗證單位。優先選 lab callback 讀到的掃描儀器，否則用 `default`；閉集合的預選若不在選單中則改用首項。Labber 不呼叫該 callback。Native 選單列出兩個維度各有同名實數一維座標的二維複數訊號。只有一個候選就預選它。所選變數的兩軸中恰有一個頻率軸，才預選另一軸為儀器軸。Axis 切換只用於 Labber 二維譜。缺可載入的二維譜、必填選擇或合法名稱時停用 OK；子類可拒絕譜並提供原因。
