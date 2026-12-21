---
date: 2026-11-19
status: active
superseded_by: null
related:
  - ../adr/0075-agent-interface-layers.md
  - ../adr/0037-measure-gui-value-lookup-resolve-once.md
  - ../adr/0065-cfg-editing.md
  - ../adr/0081-point-data-disk-sync.md
  - ../adr/0082-component-flux-frame.md
basis:
  repo:
    main: 2fe51258d42e79cfaf985dff3cf6aae2530032b2
---

# Point 與 library 資料流的摩擦

## 結論

2026-11-19，使用者決定不為 Ramsey 改寫回、不做回滾、不標記過時 tab；crosstalk 聯合求解只做 agent 腳本能呼叫的純函式。便利功能等同一問題多次出現才加，避免小功能累積後難以維護。現行原則見 [ADR-0075〈先做簡單設計，再按需加法〉](../adr/0075-agent-interface-layers.md#先做簡單設計再按需加法)；「多次」沒有定數，由使用者按個案判斷。

## 這次模擬遇到的四件事

1. **改 Ramsey 頻率。** Agent 用 measure-gui MCP 做 FTF 模擬 CZ；Ramsey 的改頻提案只寫 `$qubit.freq`；agent 到 library 手動改 pulse 時也只改了 `freq`。曾比照 `onetone/freq` 同時寫 resonator 與 readout module 的頻率，提議列出與目標 qubit 頻率相同的 drive pulse，各列可選。也考慮讓 library 持久參照 scalar，這會推翻[固定來源、不在使用時再求值的規則](../adr/0037-measure-gui-value-lookup-resolve-once.md)。另一案是不改寫回，只把手動同步寫進文件。使用者不同意只連動頻率：換頻後 gain、length 也得重校，只改 freq 是半成品。當時的 [twotone Ramsey](../../zcu_lab/v2/twotone/time_domain/t2ramsey/guide.md#next-step)和 [Mux Ramsey](../../zcu_lab/v2/mux/t2ramsey/guide.md#next-step) guide 已寫明用 Rabi 或 zigzag 重校，不另外補文件。
2. **改回工作設定。** 要手改 library 與 parameters，再各自帶 revision reload；point 檔不在 Git，receipt 只在 GUI 記憶體，不能直接還原。曾建議在文件寫明改檔前先複製三份 YAML。也比過手動具名 snapshot 加 restore，或以 receipt 為 key 保存提交後的完整狀態並提供 restore；後者會推翻不做 reverse undo 的裁定。使用者追問何必複製；複製只為留原狀，不是直接改檔有顧慮。使用者接受自行改回，不新增機制，也不更動先前 Inspect 不做 reverse undo 的裁定，現行規則見 [ADR-0089](../adr/0089-inspect-document-commit.md#library-與-inspect)。
3. **已開 tab 看不出過時。** Reload 後舊 tab 仍用原 capture。曾提唯讀的來源變更標記、收到事件就自動 Refresh，或只寫文件。自動 Refresh 違反固定來源；[ADR-0065 的固定來源](../adr/0065-cfg-editing.md#固定來源與-form-library-key)與 [ADR-0081](../adr/0081-point-data-disk-sync.md#外部改檔由-watcher-重載)已交代 reload 的作用，使用者因維護成本不加標記。
4. **工作點的 crosstalk。** Coupler 對 F1、F2 有 crosstalk，三條電流要聯合計算，agent 手算時漏算過一次。比過純求解加唯讀 RPC、再加多 device 設定命令，或只寫手算流程。使用者接受純函式，讓 agent 自己在腳本呼叫，不做 RPC，當時也不考慮 GUI 內建，因此不做多 device 設定命令；這種硬體設定也不能原子回滾。函式用法見 [Measure MCP README〈Setup 工具〉的 `solve_device_values`](../../lib/zcu_tools/mcp/measure/operations.md#setup-工具)；操作時是否會想到要用，留待後續任務觀察。

## 依據

當時的 `zcu_lab/v2/twotone/time_domain/t2ramsey/guide.md`、`zcu_lab/v2/mux/t2ramsey/guide.md` 寫回段、MCP 文件與 `lib/zcu_tools/analysis/flux.py` 可查 basis commit；調查未入庫。
