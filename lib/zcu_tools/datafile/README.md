**讀者：** framework-dev。讀寫通用 HDF5 容器、選讀欄位，或另存 Labber。

# `zcu_tools.datafile`

從 `zcu_tools.datafile` 匯入[公開名稱](__init__.py)。只用路徑工具不載入 h5py。[ADR-0080〈獨立性〉](../../../docs/adr/0080-datafile-generic-container.md#獨立性)及 [ADR-0072〈模組定位〉](../../../docs/adr/0072-module-boundaries.md#模組定位)界定通用 codec 和實驗資料的分工。

## 快速開始：讀寫一份容器

把時間和電壓存為兩份陣列。`voltage` 的維度 `time` 表示兩份資料按同一個索引對應。讀回後可另存新檔。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from zcu_tools.datafile import Container, ContainerAttrs, DataArray, load, save

container = Container(
    vars={
        "time": DataArray([0.0, 1.0], unit="s"),
        "voltage": DataArray([1.0, 2.0], dims=("time",), unit="V"),
    },
    docs={"note": {"operator": "example"}},
    groups={},
    attrs=ContainerAttrs("4.0", "example-producer", None, {}),
)
with TemporaryDirectory() as directory:
    path = Path(directory) / "data.h5"
    save(path, container)
    loaded = load(path)
    print(loaded.vars["voltage"].dims)  # ('time',)
    save(path.with_name("copy.h5"), loaded)
```

## Native major 4：獨立具名陣列

即使沒有訊號，仍可單獨保存座標與純量。以下範例只讀 `Time` 與 `metadata`，不讀 `Offset`。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from zcu_tools.datafile import Container, ContainerAttrs, DataArray, read_doc, read_variable, save

container = Container(
    vars={
        "Time": DataArray([0.0, 1e-6], unit="s"),
        "Offset": DataArray(0.0, dims=(), unit="Hz"),
    },
    docs={"metadata": {"description": "Synthetic data"}},
    groups={},
    attrs=ContainerAttrs("4.0", "example-producer", None, {}),
)
with TemporaryDirectory() as directory:
    path = Path(directory) / "data.h5"
    save(path, container)
    time = read_variable(path, "Time")
    metadata = read_doc(path, "metadata")
    print(time.values, time.unit, metadata["description"])
```

### 陣列、維度與單位

- 每份資料是 `/vars/<name>` dataset。`dims` 是 UTF-8 字串向量，順序和 NumPy 維度一致；`unit` 是 UTF-8 純量，無單位用空字串。`DataArray(..., dims=None)` 省略一維資料的維度名，保存時寫成 `(key,)`。純量的形狀是 `()`，須明寫 `dims=()`，盤上的 `dims` 是長度 0 的向量。
- 同名維度的長度必須相同，包括同一個陣列中重複出現的名稱。維度不必有同名 dataset。座標可有多個維度，也不必由其他陣列引用。容器只核對長度，不從值或形狀猜測座標關係，也不換算單位。
- `DataArray.values` 一律是 ndarray。Python `bool`、`int`、`float`、`complex`、`str` 純量及同質一維 list／tuple 分別用 bool、int64、float64、complex128 或 Unicode。空 list／tuple 預設用 float64；要指定 dtype，傳 ndarray。數值 ndarray 保留 dtype，字串存為 UTF-8，讀回為 Unicode ndarray。拒絕 `object`、structured dtype、datetime 和其他特殊 dtype。

`validate_data_arrays(arrays)` 在記憶體核對 key、rank 和同名維度長度，與 major 4 的讀寫共用規則。不開檔，也不驗證實驗欄位的單位或語意。

### 補充屬性與文件

`DataArray.attrs` 可放 `str`、`int`、`float`、`bool` 或由其中一種型別組成的一維序列。序列在 Python 中正規化為 tuple；空序列存成長度 0 的 `uint8` 向量，讀回 `()`。例如 `attrs={"unit": "annotation"}` 寫成 `attrs.unit`，不會覆蓋表示資料單位的 `unit`。讀回只去掉一層 `attrs.` 前綴。合併屬性的呼叫端須在建立 mapping 時拒絕重複 key。巢狀內容放 `/docs/<name>` 的有限 JSON object。

## Container

[`Container`](container.py) 的三個命名空間可為空。檔頭描述整份檔案。[值型別](container_models.py)不解讀實驗語意。

| 命名空間 | 內容 |
| --- | --- |
| `vars/<name>` | [`DataArray`](data_array.py) 保存值、維度、單位和補充屬性。 |
| `docs/<name>` | 有限 JSON object，保存為 UTF-8 scalar dataset。 |
| `groups/<name>` | `GroupSource` 指向 opaque HDF5 子樹。原檔讀回的子樹保留在 detached image；另供的子樹用 HDF5 copy（`expand_refs=True`）。見 [`_write_contents` 與 `copy_group`](container.py)，不把兩條路徑的 link 行為視為相同。 |
| 根屬性 | `ContainerAttrs` 保存格式版本、producer、kind 與其他有限 JSON scalar。額外屬性不得覆蓋保留名稱；null 使用 HDF5 null dataspace。 |

不同命名空間可用同一個名稱。名稱必須是非空路徑段，不含 `/` 或 NUL、不能是 `.` 或 `..`。`cfg`、`metadata`、`analysis` 和 `source` 是生產者慣例，不是保留名稱。實驗 cfg 與 Run metadata 見 [experiment〈實驗介面與資料〉](../experiment/README.md#實驗介面與資料)。

## 選擇讀寫入口

### `save` 與 `load`

[`save`](container.py) 預設拒絕既有檔案；`replace=True` 在同目錄寫好並關閉臨時檔後原子替換。失敗不破壞舊檔，這不保證斷電持久性或跨檔交易。

`load` 核對檔頭、已知節點、陣列型別和維度長度。回傳的資料已脫離來源檔，包括可重新寫入的 HDF5 子樹。修改陣列形狀可能使指向該變數的 reference 失效。

### `read_doc`、`read_docs`、`read_variable` 與 `inspect`

| 要取得 | [`container.py`](container.py) 的入口 |
| --- | --- |
| 一份文件 | `read_doc` 只驗檔頭與指定文件；壞 vars 不阻擋。只接受 major 4。 |
| 多份文件 | `read_docs` 一次開檔，逐文件回值或錯誤；檔頭或 docs group 等共同問題直接拋錯。只接受 major 4。 |
| 一份陣列 | `read_variable` 回單一 `DataArray`。只讀檔頭、vars group 和指定的 dataset。座標另按名稱讀取。 |
| 結構 | `inspect` 回檔頭、每份陣列的 shape、dims、盤上 dtype、unit 和文件、子樹名稱。核對維度長度，不解碼陣列值、補充屬性或文件內容。 |

選讀會驗哪些節點，見各函式 docstring；為何不作整檔驗證，見 [ADR-0080〈選讀單一變數〉](../../../docs/adr/0080-datafile-generic-container.md#選讀單一變數)。

### `validate_variable` 與 `json_text`

[`validate_variable`](container_nodes.py) 檢查 Labber 與離線遷移使用的附軸 `Variable`，不驗命名空間的 key、容器或 Labber 網格。[`json_text`](container_nodes.py) 使用 writer 的 encoder 驗整個 JSON object。兩者都不開檔，不改資料。

## Versions

`save`、`load`、選讀與結構檢查只接受 Native major 4。新檔設 `"4.0"`。程式依 `format_version` 判版，不從 `/vars` 的結構猜測或回退。讀寫較新 minor 與保留未知內容的規則見 [ADR-0080〈版本與相容規則〉](../../../docs/adr/0080-datafile-generic-container.md#版本與相容規則)。遇舊格式先查[存檔格式變更歷程](../../../docs/storage-format-history/INDEX.md)。

## Labber

只有光譜檔名時用 [`read_spectrum_source`](spectrum_source.py)。它依檔頭區分 Native 和 Labber。宣告 Native 的檔案只接受 major 4，讀取失敗不改用 Labber。Native 回傳完整的 `Container`，包括無關的陣列。選變數、決定裝置軸與換單位見 [analysis.fluxdep〈Spectrum projection〉](../analysis/fluxdep/README.md#spectrum-projection)。若手上是 Fluxonium 搜尋資料庫，不用光譜 reader，改查 [Database search](../analysis/fluxdep/search.md#database-search) 的資料庫入口。

### `write_labber` 與 `encode_labber_comment`

[`write_labber`](labber_writer.py) 只匯出附軸變數。輸入與 [`read_labber`](#read_labber-與低層-reader) 的輸出共用同一個型別，不直接收 Native 的 `Container`。`LabberMetadata` 由 caller 傳入。每個變數至少有一個 step axis。預設 `grouped_layout="common"` 要求共用網格：單變數寫 single log，多變數寫 [grouped v2](grouped.py)。選 `"independent"` 時，各變數可用不同網格，輸出為 [finalized grouped v1](_labber_layout.py)。一維和二維變數各保留原 identity；三維沿第一個 NumPy 軸拆成二維，identity 用 `<variable>_<i>`（從 0 起），log 名用 `<stem> - <variable> <第一軸名稱>=<該片軸值>`。三維變數的第一軸為空、派生名撞輸入 identity 或變數超過三維時，建檔前拋 `ValueError`。

要保存 cfg，由 caller 用 [`encode_labber_comment`](comment.py) 建立 root comment。它保留 cfg、可選 comment、可選 snapshot 和本地格式化時間 timestamp。cfg 或 snapshot 內含 NaN 或正負無限大的數字時，編碼會拋出 `ValueError`，不把數字改寫成字串或 null。Codec 不解讀 snapshot keys；生成時間不是 Run 起訖。缺 snapshot 的檔案怎麼辨識及讀取，見 [Labber 目標身分與 caller 命名〈如何辨識〉](../../../docs/storage-format-history/2026-10-27-labber-identity.md#如何辨識)。

### `read_labber` 與低層 reader

[`read_labber`](labber_container.py) 回 [`container_models.Container`](container_models.py) 與 `LabberMetadata`，軸按 NumPy 順序，`groups/labber` 保留原子樹與 timestamps。它和 [`load_grouped_labber_data`](grouped.py) 都按 identity 回各片二維資料，不重組三維。

要讀各 log 的 metadata、per-trace timestamps 和 Labber 內軸優先的順序，見 [`load_labber_data`、`load_labber_logs`](labber_reader.py) 及 grouped reader。它們不猜實驗語意或換單位。歷史 Instrument config 由 [storage migration](../../../migrations/storage_migration/README.md) 讀取；未知 comment keys、缺 cfg 與無 envelope 的處理見 [遷移的 Labber comment decoder](../../../migrations/storage_migration/labber_comment.py)。

## 檔名與保存責任

[`datafile.paths`](paths.py) 處理 suffix 與 caller 指定的命名規則。`reserve_labber_filepath` 計算目前未使用的序號路徑，不跨程序保留。位置、batch、ledger 和失敗隔離由 caller 負責，見 [ADR-0063〈Run 輸出位置與 writer 權責〉](../../../docs/adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)。
