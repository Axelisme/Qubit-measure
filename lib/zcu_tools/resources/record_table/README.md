**讀者：** framework-dev、lab-author。追加、匯出或分析樣本，查欄名，依歷史裝置證據換算 flux。

# `zcu_tools.resources.record_table`

## 條目樣本

從 [Entry〈樣本歷史〉](../entry/README.md#樣本歷史) 綁定元件的 JSONL 路徑。直接建 [`JsonlRecordTable`](jsonl.py) 時，沒有 `component` 只能讀取和匯出；append 不從檔名推測元件。Append 回傳當次寫入的完整隔離 row，不重讀。不查 ledger 或元件 schema，也不推導裝置或 flux 值。

`read()` 選每個 `run_id` 的最新整行，不補舊行欄位。`read(flatten=True)` 適合匯出：巢狀物件攤成點號欄，list 留在 cell。不同路徑若撞到同一欄名就報錯。缺 run_id 的行警告後略過；損壞的行或非法 run_id 不略過。精確的錯誤、信封欄位與 `latest` 行為見 [`JsonlRecordTable` 的 docstring](jsonl.py)。`export_csv` 不覆寫來源 JSONL，即使用 symlink 或 hardlink 指向它也不行。JSONL 不提供多 writer 協調或 crash recovery。

## 樣本欄名

**規則。** 量測純量放在列的最上層，欄名帶單位。單次 Run 和工作流寫同一套欄名，分析函式也收這套欄名。沒被接受的擬合，數值欄是 `null`。狀態、原因和模型診斷放在各量測自己的巢狀欄位，不佔用下列名稱。

| 欄 | 單位 | 內容 |
| --- | --- | --- |
| `t1_us`、`t1_err_us` | µs | T1 和標準誤 |
| `t2e_us`、`t2e_err_us` | µs | Echo T2 和標準誤 |
| `t2r_us`、`t2r_err_us` | µs | Ramsey T2 和標準誤 |
| `freq_mhz`、`freq_err_mhz` | MHz | 量到的 f01 和標準誤 |
| `flux_setpoint` | 儀器原生單位 | 工作流設定的 `device`、`value`、`unit` |
| `flux_frame`、`devices` | | 量測當時的 flux 校準與儀器快照 |
| `flux` | Φ₀ | 分析時用 [`flux_from_frame`](#作者-flux-換算) 算出，紀錄裡不寫 |

直接讀整份紀錄：

```python
samples = pd.read_json("records/components/Q4.jsonl", lines=True)
samples = samples.drop_duplicates("run_id", keep="last")  # 重存過的 Run 取最後一列
samples["flux"] = flux_from_frame(samples)
```

單次 Run 的 T1 和 T2 在不同列，用磁通配對：

```python
columns = ["flux", "t1_us", "t1_err_us", "t2e_us", "t2e_err_us"]
pairs = samples.groupby(samples.flux.round(4), as_index=False)[columns].first()
```

**依據。** 使用者 2026-12-30 裁定，適用全 repo，長期有效。以前工作流把數值放在巢狀欄位，分析函式讀不到，要另外攤平改名。

## 作者 flux 換算

[ADR-0082〈Record 與分析〉](../../../../docs/adr/0082-component-flux-frame.md#record-與分析)定義量測把裝置讀值與 frame 固定在 row 的理由，以及證據優先順序。不要拿現在的參數替換歷史 frame。

對 nested record 或攤平 CSV 用 [`flux_from_frame`](projection.py)。`flux_frame` 的 `offset` 和逐裝置 `period` 代入 `offset + Σ(value / period)`，period 可有符號。Row frame 的裝置值和該裝置每 Φ₀ 的 period 使用同一原生單位，因此不比對單位；只有 caller 的 `FluxFrame` fallback 要求每個有值儀器的 `value_unit` 與 `DevicePeriod.unit` 相同。

沒有 frame 或 `offset` 是 `null` 的列，表示量測時還沒校準。給了 fallback 就用它，沒給就回 NaN，用磁通範圍篩選時自然排除。格式壞掉的 row frame 照樣報錯，不用 fallback 補。

Nested 缺少裝置值和 dotted 的 NaN cell 都不計該儀器。只有 nested 保留「明寫 NaN」和「缺 key」的區別，可拒絕前者。函式的 docstring 列可用欄位、其他非法值及每列錯誤。它回傳同序 NumPy 陣列，不改來源、不讀參數檔或做單位換算。

## Flat v2 座標

[`project_device_coordinates`](projection.py) 選一個顯式 device name，把 nested 或 dotted 值投影成 `dev_value`／`dev_unit`，不猜第一個裝置或補舊 flat 欄。名稱用 [DeviceName](../../cfg_model/README.md#裝置名稱) 規則。已有 explicit flux 的列可缺裝置值。

[`validate_record_table_v2`](schema.py) 是 opt-in 整表驗證。它要求 `dev_value`、`dev_unit`，選填 `flux`，`flux_int` 和 `flux_period` 要成對且有值時 period 為正。它拒絕重複欄位及舊座標別名。`resolve_record_flux` 只驗每列用到的欄，不先驗全表，並回傳 values 與 `sources`；`explicit_mask` 從 `sources` 推導。這裡的 row frame 是 **flat** `flux_int`／`flux_period`，不是上一節的 `flux_frame`。Fallback 必須恰有一台儀器，即使表為空或全有 explicit flux 也驗這個條件。缺一半的 row frame 不回退。兩個入口的型別及錯誤見 [`schema.py` 的 docstring](schema.py)。

## 明確的歷史升級

舊 record 的 `dev_value`／`dev_unit` 要換成具名裝置時，依 [record 升級指南](../../../../docs/record-device-upgrades.md)選明確名稱和備份位置，先 dry-run，Apply 前才停 writers。[`upgrade_record_files`](upgrade.py) 逐實體行分類，不去重；dry-run 不寫，apply 持 [同機同使用者鎖](../README.md#檔案鎖) 重讀、備份原 bytes 再原子替換。一般 append 不取這把鎖。任一壞列拒整檔，其餘檔繼續。它不補 frame、component 或其他裝置欄。

- 只需 flat v2 DataFrame：用 [`migrate_record_table_v2`](schema.py) 指定來源單位並換算到 A 或 V，不原地改表。
- 要把舊 CSV 追加到條目的樣本歷史：依[舊樣本 CSV 轉 JSONL](../../../../migrations/README.md#sample-csv--jsonl)在歷史 checkout 用 `plan_sample_csv` 預覽，再決定是否追加。JSONL reader 不回退讀 CSV。
