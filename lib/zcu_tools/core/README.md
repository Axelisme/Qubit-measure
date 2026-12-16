**讀者：** framework-dev。查找跨模組共用、無狀態的型別與 codec。

# `zcu_tools.core`

本 package 定義值的形狀和轉換，不持有 GUI、資源 scope 或硬體。依賴分界見 [ADR-0072〈共享核心 core 與 cfg_model〉](../../../docs/adr/0072-module-boundaries.md#共享核心-core-與-cfg_model)。

| 入口 | 契約 |
| --- | --- |
| [`script_protocol`](script_protocol.py) | 定義 `Question[A]`、`Answer` 和 recipe 的 `OperationStatus`。Question 提供 Answer model 與驗答接縫；具體接受條件由各 `Question` subclass 定義，例如 [Recipe 寫回的 `WritebackQuestion`](../mcp/measure/recipe_writeback.py)。Future、交付與取消由 [ADR-0095〈Async 協作與控制命令〉](../../../docs/adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)的 host 負責。 |
| [`complex_codec`](complex_codec.py) | 編解碼 `{"__complex__": [re, im]}`；是否接受非有限值由消費端 schema 決定。[Entry 視圖](../resources/entry/README.md#視圖與-metadata)說明何時解 tag 或保留 raw 值；[Form 的 expression 規則](../gui/form/README.md)說明何時求值。 |
| [`json_values.json_values_equal`](json_values.py) | 比對 JSON 值時區分布林和數字，整數與浮點按數值比較。 |
| [`element.ElementIdentity`](element.py) | 用捕捉時的原始索引及名稱標識元素，不解析 alias 或決定寫入位置。 |
| [`numeric_scalar.normalize_numpy_scalar`](numeric_scalar.py) | 轉換單一 NumPy 整數或浮點值，不遞迴、不驗證有限值。 |
| [`waveform_format`](waveform_format/README.md) | 已取樣波形的格式與 API。 |

Operation 回傳值、事實與停止旗標見 [experiment 的 OperationFacts](../experiment/operations.py)。資料取數的時基與 round 型別見 [simulate〈Acquisition boundary〉](../simulate/README.md#acquisition-boundary)。配置與持久 Spec 見 [cfg_model](../cfg_model/README.md)，格式版本見 [`format_version.py`](../format_version.py)。
