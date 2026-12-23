# `waveform_assets` 參考

**讀者：** framework-dev。Arb 波形資產的格式、方法與 recipe 約束。

本檔是 [`waveform_assets.py`](waveform_assets.py) 的 owner 參考，記錄 `ArbWaveformDatabase` 的檔案格式、方法與約束。家族導覽見 [resources README](README.md)。

公開 imports 仍從 `waveform_assets` 取得。它持有 Database 與 asset scope binding；內部責任分為：

- [`_waveform_data.py`](_waveform_data.py)：資料型別、payload／array validation、numeric 限制與 preview arithmetic。
- [`_waveform_formula.py`](_waveform_formula.py)：FormulaSegment／Recipe、受限 AST、SymPy evaluation 與 rendering。
- [`_waveform_npz.py`](_waveform_npz.py)：NPZ archive 讀寫與內嵌 recipe JSON 解碼，JSON 編碼沿用 Recipe 的方法。

Formula 與 NPZ 重用 data 的驗證規則。Data 只以型別註記引用 Recipe，不在 runtime 載入 formula，避免循環依賴。

候選波形用 [`InMemoryArbWaveformCfg`](../program/v2/modules/README.md#in-memory-arbitrary-waveforms) 播放。
這些樣本只留在記憶體，不寫進資產庫。要保存選中的樣本，以 writeback 發布為 `arb` 資產，再用資產 key 更新 library 引用。

## `ArbWaveformDatabase`

每個 `ArbWaveformDatabase(root)` 物件綁定自己的 asset 目錄，以單一 `.npz` 檔儲存每筆波形。`root` 接受字串或 `Path`，建構時解析為絕對路徑並建立目錄；無法建立時傳遞 I/O 錯誤。不同物件可以交錯操作同名 asset，不共用目前 root，也沒有 instance cache 或 registry。GUI 每次操作從目前 session env 選 root，notebook 則明確建立 repository。兩者共用 formula、import 與驗證規則。

```python
repository = ArbWaveformDatabase("data/arb_waveforms/")
repository.create_from_formula(
    "my_pulse",
    {
        "segments": [{"duration": 1.0, "formula": "sin(2*pi*t)"}],
        "normalize": "peak",
        "render_samples_per_us": 2500,
    },
    overwrite=False,
)
data = repository.load("my_pulse")
```

**檔案結構**：

```
<database_path>/
    my_pulse.npz   # idata, qdata, time, optional recipe_json
```

**主要方法**：

| 方法 | 說明 |
|------|------|
| `bound_info()` / `info_at(directory)` | `bound_info` 綁定本物件的絕對 asset 目錄；static `info_at` 綁定明示的 asset 目錄，不是 entry root，不建目錄也不讀檔 |
| `path_for(data_key)` / `exists(data_key)` | 驗 key 後取得本物件的絕對路徑／檔案存在性；repository 的 `path_for` 不要求檔案存在 |
| `list()` | 只列出 sorted data keys，不開 `.npz` |
| `list_entries()` | 列出 data key 加檔案 `mtime` / `file_size` |
| `inspect(data_key)` | 載入單筆 asset 並即時計算 duration、sample count、peak Abs、recipe summary |
| `load(data_key)` / `get(name)` | `load` 取得 `ArbWaveformData`；`get` 回傳 `(idata, qdata, time)`，Q channel 全為 0 時 `qdata` 為 `None` |
| `publication_status_at(directory, data_key, samples)` | 依發布規則比較樣本，回 `absent`、`identical` 或 `different`，不寫檔或建立目錄 |
| `publish_batch(assets)` | 呼叫時檢查整組 `WaveformSamples`；迭代回傳值才發布不含 recipe 的 NPZ，依 mapping 順序產出 `created` 或 `existing` |
| `save(name, idata, time, qdata=None)` | Notebook 用的 raw 寫入；一律覆寫同名 asset，不寫 recipe（`qdata` 省略時存成全 0）。需要 collision 檢查時改用 `import_data(..., overwrite=False)` |
| `create_from_formula(data_key, recipe, *, overwrite=False)` / `update_formula(data_key, recipe)` | 渲染 formula recipe，並把 arrays 與 recipe 寫進同一個 `.npz`。`create_from_formula` 在 key 已存在且 `overwrite=False` 時拋 `data_key_exists`；`update_formula` 只更新已存在的 asset，不存在時拋 not found。建立新 recipe 或依 recipe 重新渲染，只能經這兩個方法；`import_file` 例外，會原樣保存來源 `.npz` 已有的 recipe |
| `import_file(data_key, source_path, *, overwrite=False)` / `import_data(data_key, *, idata, qdata, time, overwrite=False)` | `import_file` 驗證 `.npz`，保存來源的播放樣本與已有的 recipe，不重新渲染；`import_data` 接受記憶體中的三條 1D array，不寫 recipe。兩者都回傳寫入後的 metadata |
| `delete(...)` / `rename(...)` | 只操作 asset 檔案，不掃描 `ModuleLibrary` references |

`publish_batch` 不覆寫。Time、I、Q 逐值相同時回 `existing`，保留原 bytes 與 recipe；缺席的 Q 與全零 Q 等價。
同 key 樣本不同時，`publish_batch` 在回傳 iterator 前拋 `ArbWaveformError`，不寫任何資產檔。
新檔先寫同目錄的暫存檔，再原子建立目的檔名。若檔名在檢查後被占用，發布失敗且不覆寫。
I/O 失敗時保留已發布的前綴，不重試或 rollback，見 [ADR-0008〈Writeback proposal 與提交〉](../../../docs/adr/0008-cfg-editor-session.md#writeback-proposal-與提交)。

Formula 寫入方法 `create_from_formula`／`update_formula` 完成寫入後返回 `None`。
需要 metadata 時，caller 另呼叫 `inspect`；讀取失敗時已完成的寫入仍保留。
`import_data`、`import_file` 與 `create_from_formula` 預設以原子操作建立目的檔名。若 key 在預檢時已存在，或在發布前才被占用，方法會拋 `ArbWaveformError(reason="data_key_exists")`，不改動占用者的檔案。明示 `overwrite=True` 才允許替換同名檔。

**約束**：

- `.npz` 必須只有 `idata`、`qdata`、`time`，以及可選的 `recipe_json`；folder layout、`.npy` 與 `.csv` 不屬於支援格式。
- `.npz` 寫入路徑固定用明確 keyword (`idata`, `qdata`, `time`, optional `recipe_json`) 呼叫 `np.savez`；不要用 dynamic payload `**dict` 讓 `allow_pickle` overload 判斷變模糊。
- `idata`、`qdata`、`time` 必須是一維、同長度、finite array；`time[0] == 0` 且嚴格遞增，單位固定為 us。
- `Abs = hypot(I, Q)` 必須落在 `[0, 1]`；I/Q 可為負值。
- formula recipe 是可選資料；用 recipe 生成等於完全覆寫原本 data，並把 recipe 一起寫入同一個 `.npz`。
- `rename` 永不覆蓋新 key；`update_formula` 覆寫既有 playback arrays 與 recipe。`save` 是固定覆寫的 raw asset 便利入口。
- `rename`／`delete` 後，舊 key 的 ModuleLibrary 引用可能失效；repository 不修改引用，使用端在載入缺失 asset 時報錯。
- `ArbWaveform`（`program/v2/modules/waveform.py`）在建立波形時 lazy load asset，以完整 asset 時間軸（`time[-1]`）作為播放長度，依 generator 的 sample rate 用 `np.interp` 重採樣 I/Q；不截斷、不重設時間軸。
- Readout 的積分權重也引用 arb 資產，改依 ADC 的取樣率重採樣，見 [Program readout〈Integration weights〉](../program/v2/modules/README.md#integration-weights)。

**Preview helper**：`prepare_preview_series(data, normalize: bool) -> ArbWaveformPreview` 是純 numpy domain 函式，統一計算 peak-normalize（可選）+ I/Q/Abs 三條 series。GUI dialog 與 agent PNG service 共用此 helper，而非各自重寫 normalization 算式。

## 資產引用與提交

Library／module 的 arb 資產引用只當字串讀寫，不檢查 key 語法或資產是否存在。等到使用端解析波形讀取長度或樣本時，資產 owner 才檢查 key 並回報缺檔。實際發布資產仍驗證 key，見上方 `publish_batch`；[ADR-0008〈Arb 引用只在解析波形時檢查〉](../../../docs/adr/0008-cfg-editor-session.md#arb-引用只在解析波形時檢查)說明 Apply 為何不先檢查引用。

## FAST-DRAG 公式資產

GUI 與 notebook 共用 [`fast_drag_formula_recipe`](waveform_assets.py)，以時長、I 權重與 β 產生一段公式。Recipe 設為峰值正規化、每 µs 10000 點。NPZ 同時保存公式與渲染後的樣本。Program 仍以線性內插將樣本重採樣到 generator 格點，不在播放時求值公式。較密的樣本減少內插對遠處一光子窗功率的影響，不改其他 recipe 的預設密度。

[`default_fast_drag_name`](fast_drag_design_file.py) 依時長與載頻產生預設 key。GUI 用 `ArbWaveformPort.set_formula(overwrite=False)` 寫入，notebook 用 `ArbWaveformDatabase.create_from_formula(overwrite=False)`。兩者都用 `register_fast_drag_asset` 選名。若重名，包括選名後才被占用，從 `_2` 起找下一個未用的 key。註冊不讀取或修改 pulse。另存的[設計檔](fast_drag_design_file.py)保留載頻、避開窗與係數，供設計器還原。

## 資產與 recipe 約束

Data key 符合 `^[A-Za-z][A-Za-z0-9_]*$`，單一檔案為 `<data_key>.npz`。`validate_arb_data_key(key)` 只檢查語法，不合規時拋 `ArbWaveformError`。
`core.waveform_format` 擁有 NPZ keys、arrays 與 JSON 語法驗證。Resources 管理實體 I/O 與 formula 語意，將格式錯誤轉成既有 ArbWaveformError，保留 reason、diagnostics 與 cause。Program/sim 只播放 samples，不重新驗 formula。
`bound_info().path_for(key)` 回傳 capture-bound 絕對路徑，只驗 key 與檔存在。操作其他 repository 或切換 session context 不改這個 capability。`duration`／`samples` 每次讀取原目錄的現在 bytes，不凍結 samples；刪檔後依既有 missing-key 契約失敗。Native arb 透過 from_core 取得必填 path，序列化 key/path，不保留 provider、不附帶 NPZ、不凍結 bytes。
載入拒絕未知 key；`recipe_json` 解析失敗時回報格式錯誤。
三條 playback array 同長且長度介於 2 與 `MAX_ARB_WAVEFORM_SAMPLES = 1_000_001`；
匯入 raw `.npz` 的 time 軸可不等距，但必須從 0 開始並嚴格遞增。
`inspect` 即時計算衍生摘要，不另存 duration、sample count 或 `peak_abs`。

Formula recipe 必須有 `segments` 與 `normalize`，可以另加 `render_samples_per_us`。
其餘欄位一律拒絕。每段有正的 `duration` 和非空的 `formula`；解析時去除前後空白，
保存時保留原字串。每段一條 SymPy-compatible expression，
實數輸出進 I，複數輸出分配到 I/Q。`t` 是段內時間，`T` 是全長時間，單位都是 us。
總長是各段 duration 的和，增刪段不會重新分配其他段的長度。除最後一段含終點外，
每段使用半開區間，內部交界點交給下一段。條件式 `Piecewise` 不屬於支援的 v1 expression。

`render_samples_per_us` 是每 µs 的樣本數，必須是有限正數，不接受布林值或字串。
省略時以每 µs 1000 點渲染，序列化也不補寫欄位。渲染以
`round(總時長 µs × 密度) + 1` 個點覆蓋完整時間軸，含起點與終點。
密度無效或樣本數超過 1,000,001 時，recipe 錯誤的 `data.path` 為 `render_samples_per_us`。
資產建立、`validate_formula` 產生的預覽樣本與 `update_formula` 重算都使用 recipe 的密度。
舊版 recipe reader 會拒絕含新欄位的資產，見[格式史](../../../docs/storage-format-history/arb-formula-render-density.md)。

### 渲染密度欄位的決策

Recipe 以選填欄位 `render_samples_per_us` 記錄渲染密度，不加版本欄位。例如 FAST-DRAG recipe 寫 `"render_samples_per_us": 10000`；其他 recipe 省略欄位，照舊以每 µs 1000 點渲染，JSON 不變。這條只決定公式樣本怎麼算與怎麼存：program 照舊對存下的樣本線性內插，不在播放時求值公式。日後格式需要不相容的改動時，再評估版本欄位。使用者 2026-12-02 同時採用這個欄位格式與編輯器的密度欄位：「好，这两个都采用建议」。比較過的選項見[討論紀錄](../../../docs/discussions/2026-12-02-fast-drag-formula-render-density.md)。

`normalize` 必填，只接受 `none`、`peak`。`none` 對超出單位幅度的輸出 fast-fail；
`peak` 以全長 `max(hypot(I, Q))` 同時縮放 I/Q，正 peak 即使小於 1 也放大至 1，
零波形保持零。播放讀取保存的 arrays，不依 recipe 在播放時重新渲染。
資產 key 可被 ModuleLibrary 引用；rename/delete 不掃描也不改寫這些引用，失效 key 由使用端處理。

GUI 建立新 recipe 的隱藏預設是 `peak`，編輯已有 recipe 時保留原 `normalize`。
GUI validation 失敗時禁用 Save；agent-facing validation 提供具名 reason。
這些是操作端的呈現政策，repository 仍負責共同驗證與渲染。
