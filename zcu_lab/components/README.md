**讀者：** lab-author、agent。查找 component model、接線欄位與名稱引用的用途。

# 元件

Component 保存校準、wiring 與 module 引用，不是 Program 可執行的 cfg。Core 要宣告可執行的 pulse 或讀出，從[實驗教學的 core 定義](../tutorial/03-experiment.md#2-在-corepy-定義資料與量測)查型別。呼叫 [`zcu_lab.components.register_all`](__init__.py) 將 Lab 的 model、角色與文件版本放進接收端的 `ComponentRegistry`；import 不註冊。新增欄位與註冊的走法見 [Component 教學](../tutorial/01-components.md)。框架和 Lab 的分工見 [ADR-0072〈Lab 定義與組合根〉](../../docs/adr/0072-module-boundaries.md#lab-定義與組合根)。

| Kind | Model 與用途 |
| --- | --- |
| `resonator` | [`ResonatorSchema`](resonator.py)：頻率、線寬、飛行時間和單音接線。 |
| `group/mux` | [`MuxGroupSchema`](mux.py)：有序 resonators、可選的對應 qubits 與 group wiring。 |
| `device/current_source` | [`BuiltinComponent`](base.py)：DC 來源的元件記錄，不是 driver。 |
| `amplifier/jpa` | [`JpaSchema`](jpa.py)：pump 與 bias 校準和裝置名。 |
| `qubit/fluxonium` | [`QubitSchema`](fluxonium.py)：共用 qubit 校準及 EJ、EC、EL。 |
| `qubit/transmon` | [`TransmonSchema`](transmon.py)：共用 qubit 校準及 EJmax、EC、d。 |

## 元件文件版本

[`PARAMETER_SCHEMA_POLICY`](parameter_upgrades.py) 定義整份元件文件的版本。Runtime 不就地升級 global、point 或 template。舊檔先依[升級順序](../../docs/parameter-upgrades.md#先改檔名再升級內容)處理檔名，再升內容。版本形狀與歷史轉換見 [Component flux v3](../../docs/storage-format-history/component-flux-v3.md)，Lab 擁有分類與轉換，執行與 I/O 分工見 [ADR-0090〈Component 文件版本與明確升級〉](../../docs/adr/0090-working-document-validation.md#component-文件版本與明確升級)。

## Qubit flux frame

Runtime 的 `flux` 是 [`QubitFluxSchema`](qubit.py)，未校準可留 `{offset: null, period: {}}`。不要把擬合用的 `QubitFluxCalibration` 寫進元件；half／integer 是投影讀數。零輸出 offset、signed period、單位與缺裝置值的算法見 [ADR-0082〈Component 保存 offset 與 signed periods〉](../../docs/adr/0082-component-flux-frame.md#component-保存-offset-與-signed-periods)，常用換算由 [`zcu_tools.analysis.flux`](../../lib/zcu_tools/analysis/flux.py) 提供。Mux group 不另存 qubit 校準。

## Wiring

Wiring 由各 kind 宣告，不從 [`BuiltinComponent`](base.py) 繼承。下表是各 kind 宣告的欄位，表單只用這些欄位當初值。

一個元件接多條線時，在 `wiring` 自己加 key，例如 `wiring: {ch: 14, ch_4_5: 2}`，再於表單填 `$qubit.wiring.ch_4_5`。名稱自取，每個 key 存一個非負整數，其他值會報驗證錯誤。加過的 key 不會自動用到任何表單。拼錯宣告欄位的名稱會變成新的 key，沒有 warning。在 Inspect 增刪 key 見 [Parameters](../../lib/zcu_tools/gui/session/ui/README.md#inspect)。

**依據。** 使用者 2026-12-23 裁定。通道沿用一個 key 一個整數的慣例，不改成列表。頻段欄位不預先宣告，新 entry 只有使用者需要的 key。


| Kind | 填哪裡 |
| --- | --- |
| `resonator` | `ch`、`ro_ch`：單音 generator 與 ADC。 |
| 兩種 qubit | `ch`、`lo_flux_ch`：drive generator 與local fast-flux channel，不是 DC 裝置名。 |
| `group/mux` | `gen_ch`、`ro_ch` 列表：group 自己的 mux generator 與逐 tone ADC；不從 scalar pulse wiring 推導。 |
| `amplifier/jpa`、`device/current_source` | 無 wiring。 |

Group 必須有 `wiring`，未知時可填 `wiring: {}`。提供 ADC 列表時，`ro_ch[i]` 對應 `resonators[i]` 且等長。欄位允許的空值見 [`MuxWiringSchema`](mux.py)。若表單要從 wiring 取 ADC 而該欄未知，對應 tone 的 ADC 就留空必填；其餘初值見 [Mux readout 與表單初值](../v2/mux/README.md#mux-readout-與表單初值)。Group、adapter 與 Program 的責任見 [ADR-0072〈Mux group 是實驗室的 component 定義〉](../../docs/adr/0072-module-boundaries.md#mux-group-是實驗室的-component-定義)。

## 角色與引用

[`register_all`](__init__.py) 註冊的 role 是元件編輯器的 kind 篩選，不是 GUI alias。新增 role 或引用失敗時，見 [Entry〈角色與失敗〉](../../lib/zcu_tools/resources/entry/README.md#角色與失敗)。

| 字串欄位 | 填入的名稱 |
| --- | --- |
| Qubit `resonator` | Readout resonator 元件，例如 `R1`。 |
| Resonator `amplifier` | Readout amplifier 元件，例如 `J1`。 |
| Qubit `flux_dev` | 主要 DC 線裝置，例如 `Q1_bias`。 |
| Mux group `flux_dev` | Global coil 裝置，例如 `coil_bias`，不依賴是否宣告 qubits。 |
| JPA `flux_dev`、`rf_source` | Bias DC 和 pump RF 裝置，可填 null。 |

填裝置名不等於已連線。Form 在 Open／Reset 用 `flux_dev` 填可覆寫的裝置初值，缺值留空；Run 用選定的已連線 driver，不從 component 取得 driver。字串存名稱，不存 `$role.field`；在使用處才解析目標。共用靜態單位見 [Lab〈元件欄位單位〉](../README.md#component-欄位單位)，裝置名到 flux 計算的界線見 [ADR-0082](../../docs/adr/0082-component-flux-frame.md)。
