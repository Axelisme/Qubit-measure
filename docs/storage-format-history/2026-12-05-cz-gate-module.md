**讀者：** operator、lab-author、framework-dev、agent。辨識 CZ gate 改存為單一 library module 後的 library、point 與實驗 cfg 格式，以及舊資料的處理。

# CZ gate 改存為單一 library module

本頁記錄 2026-12-05 當時的格式。Library 後來[拿掉分組並升到 3.0](2026-12-24-library-names.md)，2.x 檔要先升級才能開啟。

2026-12-05 起，一個 CZ gate 存成 library `gates` 分區中的一筆 `gate/cz`，由 coupler 的 `module.cz` slot 選用。同批改了三種長期保存的資料：module library 容器版本、point 上 CZ 的存放位置，以及 15 個 two_qubit／heralded 實驗的 cfg schema major。

## Module library 2.1

新檔頭為 `format: zcu.module-library`、`format_version: '2.1'`。元件下可有 `gates` 分區，項目為 `type: gate/cz`：

| 欄位 | 內容 |
| --- | --- |
| `qubit1`、`qubit2` | 第一、第二顆 qubit 的元件名 |
| `pulse_qubit1`、`pulse_qubit2` | 兩條線的 inline pulse；不接受 pulse key，波形仍可引用 waveform key 或 arb 資產 |
| `correction_qubit1_deg`、`correction_qubit2_deg` | 兩顆 qubit 的 local Z 修正角（度），未校準為 null |

2.0 的 library 照常讀取，讀取快照的版本顯示為 2.1。讀取與空 edit 不改原檔。第一次有實際變更的 edit 寫成 2.1。Clone 逐 byte 複製來源，2.0 檔複製後仍是 2.0。子 pulse 寫成 pulse key 的 gate 列為 invalid entry，同檔其他項目照常可用。

引入 commit：`4d8607bda`（`gates` 分區與 `gate/cz`）、`b3c8c8b92`（子 pulse 限 inline）。

## Point 上的 CZ 位置

`$coupler.module.cz` 指向 gate 的 library key，例如 `coupler.gates.cz`。Runtime 不再讀下列舊位置：

- `$coupler.module.cz_qubit1`、`$coupler.module.cz_qubit2` 兩個 slot，更早的名稱是 `cz_f1`、`cz_f2`。
- `$coupler.ext.cz_phase`，含更早的 `correction_f1_deg`／`correction_f2_deg`。

沒有自動遷移，runtime 也不改檔。舊 point 依 [two-qubit 指南〈重綁舊 point〉](../../zcu_lab/v2/two_qubit/guide.md#rebind-an-old-point) 手動重綁。各入口在下表的 commit 停止讀舊位置；`7521adbc8` 移除剩餘的舊型別，並把 repo 自帶範本與 fixture 改成 gate。

## 實驗 cfg schema major

下列實驗的 cfg 把 `drive`（部分實驗另有 `phase_pair`）合併為 `gate`，依 [ADR-0063 的 cfg 欄位改名規則](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本) 升 major。舊結果檔照常 Load，資料與 metadata 都在；cfg major 不符，不還原到表單。

| 實驗 | `cfg_schema_version` | commit |
| --- | --- | --- |
| `two_qubit/local_z` | 7.0 → 8.0 | `b9476b3f8` |
| `two_qubit/rb` | 8.0 → 9.0 | `b9476b3f8` |
| `heralded/local_z` | 2.0 → 3.0 | `b9476b3f8` |
| `heralded/rb` | 5.0 → 6.0 | `b9476b3f8` |
| `two_qubit/cz_amplitude` | 7.0 → 8.0 | `c3c08d6a3` |
| `two_qubit/conditional_phase` | 8.0 → 9.0 | `c3c08d6a3` |
| `two_qubit/constructive_phase` | 6.0 → 7.0 | `c3c08d6a3` |
| `heralded/cz_amplitude` | 2.0 → 3.0 | `c3c08d6a3` |
| `heralded/conditional_phase` | 5.0 → 6.0 | `c3c08d6a3` |
| `two_qubit/chevron` | 6.0 → 7.0 | `0dcaadd44` |
| `two_qubit/conditional_spectroscopy` | 8.0 → 9.0 | `0dcaadd44` |
| `two_qubit/cz_optimize` | 6.0 → 7.0 | `0dcaadd44` |
| `heralded/chevron` | 2.0 → 3.0 | `0dcaadd44` |
| `heralded/conditional_spectroscopy` | 4.0 → 5.0 | `0dcaadd44` |
| `heralded/cz_optimize` | 3.0 → 4.0 | `0dcaadd44` |

## 原因與依據

同一個 CZ 原本拆成兩支 library pulse、兩個 slot 和一筆 `ext.cz_phase`，寫回時可能只更新其中一部分。選項、使用者原話與被否決的方案見 [CZ gate 討論紀錄](../discussions/2026-12-05-cz-gate-module.md)；現行的 key 與 slot 規則見 [ADR-0072](../adr/0072-module-boundaries.md#library-key-與-module-slot)。整批於 `53feb4a23` 合併進 main。
