# Record flux frame

**讀者：** operator、lab-author、framework-dev、agent。辨識歷史與現行 record frame，選擇分析 fallback 並處理缺值。

## 歷史形狀

早期單儀器 flat row-frame：

```json
{"run_id":"run-a","devices":{"bias":{"value":0.5,"value_unit":"V"}},"flux_int":0.1,"flux_period":0.8}
```

Main v2 的 component 模型產生每台儀器自己的參考點：

```json
{"run_id":"run-b","component":"Q1","devices":{"bias":{"value":0.5,"value_unit":"V"},"coil":{"value":0.1,"value_unit":"A"}},"flux_frame":{"bias":{"integer":0.1,"half":0.5,"period":0.8},"coil":{"integer":0.0,"half":-0.2,"period":-0.4}}}
```

歷史 v2 公式為 `Σ(value - integer) / period`，所有儀器停在各自 integer 時 flux 為零。
上例為 0.25 Φ0。這是歷史形狀，不是目前 reader 支援的 row frame。
Component 升級不重寫這些 records。

## 現行 v3 frame

Record 沒有獨立版本標頭，現行 frame 複製 component 的 `{offset, period}`：

```json
{"run_id":"run-c","component":"Q1","devices":{"bias":{"value":0.5,"value_unit":"V"},"coil":{"value":0.1,"value_unit":"A"}},"flux_frame":{"offset":-0.125,"period":{"bias":0.8,"coil":-0.4}}}
```

按 [Record table〈作者 flux 換算〉](../../lib/zcu_tools/resources/record_table/README.md#作者-flux-換算)，上例仍為 0.25 Φ0。
CSV 校準欄位是 `flux_frame.offset`、`flux_frame.period.bias`、`flux_frame.period.coil`。
儀器值在 `devices.bias.value` 與 `devices.coil.value`，各用原生單位。
未校準 frame 為 `{offset: null, period: {}}`。

Lab adapters 使用同次 Run 的 parameter capture，devices 來自 Run-start snapshot。
Workflow 使用該次 Plan 捕捉的 frame。Notebook 作者量測前捕捉後經 accept 明傳。
Append owner 加 [component 信封](record-component.md)。採集時的 frame 不以新校準替換，見 [ADR-0082〈Record 與分析〉](../adr/0082-component-flux-frame.md#record-與分析)。
Fluxdep record 另存被掃 device、原始 half、integer 與正的 period，這些是擬合點，不是 component 欄位。量測寫回如何另提 signed period 與 offset，見 [Lab 的 `fluxdep_writeback_items`](../../zcu_lab/v2/support/measure/writeback_helpers.py) 的方向與初值契約。

## 舊資料與 fallback

Reader 不自動解讀歷史 flat 或 v2 per-device frame，也不自動寫回升級。沒有 row frame 時（包括只有舊 flat 欄位的列），可在確認歷史校準與單位後明傳 fallback。已有 v2 per-device frame 時，先在分析副本轉成現行形狀，不能用 fallback 繞過。

逐列的證據順序、nested／dotted 缺值及 fallback 契約見 [Record table〈作者 flux 換算〉](../../lib/zcu_tools/resources/record_table/README.md#作者-flux-換算)。獨立的 [flat v2 座標介面](../../lib/zcu_tools/resources/record_table/README.md#flat-v2-座標) 與 component schema v3 是不同版本線。

## 相關契約

- [ADR-0082](../adr/0082-component-flux-frame.md) 定義 writeback 與版本邊界。
- [Analysis owner](../../lib/zcu_tools/analysis/README.md#多-device-flux-座標) 定義純數學與具名型別。
- [Component v3 歷程](component-flux-v3.md) 定義升級公式與 half 分支。
