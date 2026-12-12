# `zcu_tools.datafile`

**讀者：** framework-dev。讀寫通用 HDF5 容器、選讀單一欄位，或另存 Labber。

## 快速開始：讀寫一份容器

在暫存目錄寫入一個有具名軸的 [`Variable`](#container)，再讀回同一份 [`Container`](#container)。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from zcu_tools.datafile import Axis, Container, ContainerAttrs, Variable, load, save

container = Container(
    vars={"voltage": Variable(np.array([1.0, 2.0]), (Axis("time", "s", np.array([0.0, 1.0])),), "V")},
    docs={"note": {"operator": "example"}},
    groups={},
    attrs=ContainerAttrs("3.0", "example-producer", None, {}),
)
with TemporaryDirectory() as directory:
    path = Path(directory) / "data.h5"
    save(path, container)
    loaded = load(path)
    save(path.with_name("copy.h5"), loaded)
```

## Container

資料與實驗語意分開。所有公開名稱都從 `zcu_tools.datafile` 匯入，package root 按需載入實作；只用路徑工具不需要 h5py。Import contract `datafile-standalone` 禁止它匯入其他 framework package。見 [ADR-0080](../../../docs/adr/0080-datafile-generic-container.md) 與 [ADR-0072〈模組定位〉](../../../docs/adr/0072-module-boundaries.md#模組定位)。

| 命名空間 | `Container` 欄位 | 內含資料 |
| --- | --- | --- |
| `vars/<name>` | `vars` | `Variable(values, axes, unit)`：整數、浮點或複數 NumPy 陣列，容許 NaN。 `Axis(name, unit, values)` 按 NumPy 維度排列，長度要配對。Scalar 沒有軸。HDF5 用 dimension scales 把 `values` 連到 `axes/<axis-name>`。 |
| `docs/<name>` | `docs` | 有限的 `JsonObject`，寫成 UTF-8 scalar dataset。不接受 NaN、Infinity 或隱式 NumPy 轉型，不解釋鍵。 |
| `groups/<name>` | `groups` | `GroupSource` 指向 opaque HDF5 子樹，連同 attributes、links 和內部 references 原樣複製。 |

每個命名空間都可以為空，也可以跟其他命名空間重用名稱。名稱是單一非空路徑段，不含 `/`、NUL，不能是 `.` 或 `..`。同一變數不能重複使用軸名。

`ContainerAttrs(format_version, producer, kind, extra)` 提供第四個欄位 `attrs`。新檔明設版本 `"3.0"` 與 producer，`kind` 可為 `None`。固定的 `format="zcu.container"` 和其他保留根屬性不能由 `extra` 覆寫。`extra` 只接受有限 JSON scalar；null 寫成 HDF5 null-dataspace attribute。

`cfg`、`metadata`、`analysis` 和 `source` 是生產者慣例，不是保留名稱。`zcu_tools.experiment` 擁有 run 型別與 cfg 驗證，`experiment.artifacts.AnalysisDocument` 擁有 analysis JSON 信封。見 [experiment〈實驗介面與資料〉](../experiment/README.md#實驗介面與資料)。

## 選擇讀寫入口

下列入口都從 `zcu_tools.datafile` 匯入。參數與失敗細節見各符號的 docstring。

### `save` 與 `load`

`save(path, container, *, replace=False)` 寫到指定路徑，預設拒絕既有檔案。它在同目錄寫臨時檔，關檔後才發布。`replace=True` 原子替換；失敗保留原目的檔並清理臨時檔。這不是跨檔交易，也不保證斷電後可恢復。

`load(path)` 關檔後回傳 `Container`。陣列、文件和子樹都已脫離來源檔。`GroupSource` 持有 detached file image，原檔刪除或改名仍可寫回。呼叫端也可用 `GroupSource(existing_path, "/subtree")` 提供子樹。若修改變數形狀，指向該變數的 HDF5 references 不保證仍有效。

### `read_doc`、`read_docs`、`read_variable` 與 `inspect`

| 需要 | 呼叫與回傳 | 不讀什麼 |
| --- | --- | --- |
| 一份文件 | `read_doc(path, name)` 回 detached `JsonObject`。只讀 header 與具名文件。 | 其他文件、vars、groups。壞 vars 不妨礙讀合法文件。 |
| 多份文件 | `read_docs(path, names)` 一次開檔讀取 tuple 內的名稱。回傳 dict，每個值是 detached `JsonObject` 或讀該文件時的錯誤。 | 未指定的文件、vars、groups。 |
| 一個變數 | `read_variable(path, name)` 與 `load` 共用解碼器。只驗 header、vars 和指定變數，回 detached `Variable` 的值、座標與單位。 | 其他變數、docs、groups。 |
| 結構 | `inspect(path)` 回 `ContainerInfo`，含 header、var schema 與 doc/group 名稱。各軸的 values 是空陣列。 | 文件內容、信號和座標值。 |

局部讀取和 `load` 接受同一版本範圍。局部讀取成功不表示整檔有效。單讀時，非法名稱報 `ValueError`，缺名稱報指明來源及名稱的 `KeyError`，壞格式、文件或變數連結報指明來源檔的 `FormatError`。單讀與 `inspect` 直接傳遞檔案 I/O 錯誤；`inspect` 的格式錯誤也指出來源。`read_docs` 遇到非法名稱、開檔失敗、壞 header 或壞 docs group 直接拋錯，不回逐份結果。

### `validate_variable` 與 `json_text`

- `validate_variable(variable)` 不開檔。它與 native／Labber writer 共用數值 dtype、rank 與軸數、合法且唯一的軸名、一維座標及對應長度檢查。失敗拋 `ValueError`，不改陣列。它不驗外層 key、整份容器、Labber 網格、有限值、單位或統計語意。通過不保證日後修改仍合法或寫檔成功。由 [`zcu_tools.experiment`](../experiment/README.md#實驗介面與資料) 驗證後選擇匯出的變數；writer 只使用收到的變數。
- `json_text(value)` 用 writer 同一 encoder 驗證並編碼完整的有限 JSON object。任意深度有非法值都拋 `ValueError`。它不改文件也不做 I/O，可在建立輸出目錄前呼叫。

## Versions

Reader 接受 `zcu.container` 3.x 的任一 minor。Load、修改、save 會保留檔案版本與未知的 vars、docs、groups 及額外根屬性，不降低 minor。格式名不符或 major 不等於 3 都拒絕，包括舊 `zcu.experiment-data` 2.x。

## Labber

手上只有光譜檔名時，呼叫 [`read_spectrum_source(filepath)`](spectrum_source.py)。它依檔頭回傳 `Container` 或 `LabberData`；宣告為 native 的檔案若讀取失敗，不會回退到 Labber。要選變數、決定裝置軸或換頻率單位，接著使用 [`analysis.fluxdep.native`](../analysis/fluxdep/README.md#spectrum-projection)。Fluxonium 搜尋資料庫不是量測譜；它的 metadata reader 是 [`gui.app.fluxdep.database.read_fluxdep_database_info`](../gui/app/fluxdep/database.py)。

### `write_labber` 與 `encode_labber_comment`

`write_labber(destination, container, *, metadata=None, grouped_layout="common")` 是獨立於容器序列化的 codec。它只使用 vars，不解釋 docs 或 groups。呼叫端用 `LabberMetadata` 明傳 comment、tags、project、user、creation_time。需要 cfg comment envelope 時，自行呼叫 `encode_labber_comment(values, comment, snapshot=...)`。Snapshot 是選填 JSON object；experiment saver 把歷史 point、roles 與 cfg 一起帶入。Codec 只驗有限 JSON，不解釋 snapshot keys，也不改容器或 wire version。

- 每個變數至少要有一個 step axis，否則在建立檔案前拋 `ValueError`。
- 一個變數寫一個 log。多個變數預設用 `"common"`，要求共用網格。
- `grouped_layout="independent"` 時，每個一維或二維變數有獨立的 root／`Log_N`，保留原 identity 與 log 名稱。三維變數沿第一個 NumPy 軸拆成二維 log，依序寫 root、`Log_2`、`Log_3` 等。各片 identity 為 `<variable>_<i>`，`i` 從 0 起算；log 名為 `<stem> - <variable> <第一軸名稱>=<該片軸值>`。若第一軸是 tone，就為每個 tone 寫一個二維 log。軸名和軸值直接取自變數。
- 第一軸為空的三維變數、派生 identity 與輸入變數名相撞、或 independent 變數超過三維時，都在建檔前拋 `ValueError`。拆片不改 common grid 檢查或低層讀寫的維度支援。Independent writer 直接產生有 marker 且標為 finalized 的 grouped v1，不寫中介容器。

### `read_labber` 與低層 reader

`read_labber(path)` 回傳 `(Container, LabberMetadata)`，保留 NumPy 軸順序。`groups/labber` 保留原 Labber 子樹與 timestamps。`read_labber` 和 `load_grouped_labber_data` 都按派生 identity 回傳各片二維資料，不重組成三維。

要直接讀 per-trace timestamps，使用 `load_labber_data`、`load_labber_logs` 或 `load_grouped_labber_data`。低層 codec 保留 Labber 內軸在前的順序與完整 metadata，不猜實驗語意或換單位。歷史 Labber Instrument config 和 comment 的解碼只在 [`migrations/storage_migration/`](../../../migrations/storage_migration/)。

## 檔名與保存責任

[`datafile.paths`](paths.py) 只處理 suffix 與呼叫端指定的檔名規則。`reserve_labber_filepath(filepath)` 計算當下未被使用的序號路徑，不跨程序保留。保存位置、batch、ledger 和失敗隔離由呼叫端負責，見 [ADR-0063](../../../docs/adr/0063-persistence-ownership.md)。
