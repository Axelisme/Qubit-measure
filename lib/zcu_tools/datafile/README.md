**讀者：** framework-dev。讀寫通用 HDF5 容器、選讀欄位，或另存 Labber。

# `zcu_tools.datafile`

從 `zcu_tools.datafile` 匯入[公開名稱](__init__.py)。只用路徑工具不載入 h5py。[ADR-0080〈獨立性〉](../../../docs/adr/0080-datafile-generic-container.md#獨立性)及 [ADR-0072〈模組定位〉](../../../docs/adr/0072-module-boundaries.md#模組定位)界定通用 codec 和實驗資料的分工。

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

[`Container` 及各值型別](container_models.py)不解讀實驗語意。選擇位置時，先區分資料是否需要座標、是否是有限 JSON，或是否要保留完整 HDF5 子樹。

| 命名空間 | 內容 |
| --- | --- |
| `vars/<name>` | `Variable` 保存數值陣列和按 NumPy 維度排列的具名軸；HDF5 用 dimension scales 關聯座標。 |
| `docs/<name>` | 有限 JSON object，保存為 UTF-8 scalar dataset。 |
| `groups/<name>` | `GroupSource` 指向 opaque HDF5 子樹。原檔讀回的子樹保留在 detached image；另供的子樹用 HDF5 copy（`expand_refs=True`）。見 [`_write_contents` 與 `copy_group`](container.py)，不把兩條路徑的 link 行為視為相同。 |
| 根屬性 | `ContainerAttrs` 保存格式版本、producer、kind 與其他有限 JSON scalar。額外屬性不得覆蓋保留名稱；null 使用 HDF5 null dataspace。 |

三個命名空間可為空，可互用名稱。名稱必須是非空路徑段，不含 `/` 或 NUL、不能是 `.` 或 `..`。同一變數不重用軸名。`cfg`、`metadata`、`analysis` 和 `source` 是生產者慣例，不是保留名稱。實驗 cfg 與 Run metadata 見 [experiment〈實驗介面與資料〉](../experiment/README.md#實驗介面與資料)。

## 選擇讀寫入口

### `save` 與 `load`

[`save`](container.py) 預設拒絕既有檔案；`replace=True` 在同目錄寫好並關閉臨時檔後原子替換。失敗不破壞舊檔，這不保證斷電持久性或跨檔交易。

同檔的 `load` 回傳已脫離來源檔的內容，包括可重新寫入的 HDF5 子樹。修改陣列形狀可能使指向該變數的 reference 失效。

### `read_doc`、`read_docs`、`read_variable` 與 `inspect`

| 要取得 | [`container.py`](container.py) 的入口 |
| --- | --- |
| 一份文件 | `read_doc` 只驗檔頭與指定文件；壞 vars 不阻擋。 |
| 多份文件 | `read_docs` 一次開檔，逐文件回值或錯誤；檔頭或 docs group 等共同問題直接拋錯。 |
| 一個變數 | `read_variable` 只驗檔頭、vars group 和指定變數，不讀其他變數或 docs/groups。 |
| 結構 | `inspect` 回檔頭、schema 與 doc/group 名稱，不讀文件內容或陣列值。 |

選讀會驗哪些節點，見各函式 docstring；為何不作整檔驗證，見 [ADR-0080〈選讀單一變數〉](../../../docs/adr/0080-datafile-generic-container.md#選讀單一變數)。

### `validate_variable` 與 `json_text`

[`validate_variable`](container_nodes.py) 檢查 native／Labber 共用的陣列和軸規則，不驗命名空間的 key、容器或 Labber 網格。[`json_text`](container_nodes.py) 使用 writer 的 encoder 驗整個 JSON object。兩者都不開檔，不改資料。

## Versions

新檔設 `"3.0"`。讀寫前要確認接受的格式、可否讀較新 minor，以及哪些未知內容會保留，見 [ADR-0080〈版本與相容規則〉](../../../docs/adr/0080-datafile-generic-container.md#版本與相容規則)。遇舊格式先查[存檔格式變更歷程](../../../docs/storage-format-history/INDEX.md)。

## Labber

只有光譜檔名時用 [`read_spectrum_source`](spectrum_source.py)。依檔頭回 `Container` 或 `LabberData`；native 讀取失敗不回退 Labber。選變數、決定裝置軸與換單位見 [analysis.fluxdep〈Spectrum projection〉](../analysis/fluxdep/README.md#spectrum-projection)。若手上是 Fluxonium 搜尋資料庫，不用光譜 reader，改查 [Database search](../analysis/fluxdep/search.md#database-search) 的資料庫入口。

### `write_labber` 與 `encode_labber_comment`

[`write_labber`](labber_writer.py) 只匯出 vars；`LabberMetadata` 由 caller 傳入。每個變數至少有一個 step axis。預設 `grouped_layout="common"` 要求共用網格：單變數寫 single log，多變數寫 [grouped v2](grouped.py)。選 `"independent"` 時，各變數可用不同網格，輸出為 [finalized grouped v1](_labber_layout.py)。一維和二維變數各保留原 identity；三維沿第一個 NumPy 軸拆成二維，identity 用 `<variable>_<i>`（從 0 起），log 名用 `<stem> - <variable> <第一軸名稱>=<該片軸值>`。三維變數的第一軸為空、派生名撞輸入 identity 或變數超過三維時，建檔前拋 `ValueError`。

要保存 cfg，由 caller 用 [`encode_labber_comment`](comment.py) 建立 root comment。它保留 cfg、可選 comment、可選 snapshot 和本地格式化時間 timestamp。cfg 或 snapshot 內含 NaN 或正負無限大的數字時，編碼會拋出 `ValueError`，不把數字改寫成字串或 null。Codec 不解讀 snapshot keys；生成時間不是 Run 起訖。缺 snapshot 的檔案怎麼辨識及讀取，見 [Labber 目標身分與 caller 命名〈如何辨識〉](../../../docs/storage-format-history/2026-10-27-labber-identity.md#如何辨識)。

### `read_labber` 與低層 reader

[`read_labber`](labber_container.py) 回 `Container` 與 `LabberMetadata`，軸按 NumPy 順序，`groups/labber` 保留原子樹與 timestamps。它和 [`load_grouped_labber_data`](grouped.py) 都按 identity 回各片二維資料，不重組三維。

要讀各 log 的 metadata、per-trace timestamps 和 Labber 內軸優先的順序，見 [`load_labber_data`、`load_labber_logs`](labber_reader.py) 及 grouped reader。它們不猜實驗語意或換單位。歷史 Instrument config 由 [storage migration](../../../migrations/storage_migration/README.md) 讀取；未知 comment keys、缺 cfg 與無 envelope 的處理見 [遷移的 Labber comment decoder](../../../migrations/storage_migration/labber_comment.py)。

## 檔名與保存責任

[`datafile.paths`](paths.py) 處理 suffix 與 caller 指定的命名規則。`reserve_labber_filepath` 計算目前未使用的序號路徑，不跨程序保留。位置、batch、ledger 和失敗隔離由 caller 負責，見 [ADR-0063〈Run 輸出位置與 writer 權責〉](../../../docs/adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)。
