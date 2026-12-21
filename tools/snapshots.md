**讀者：** framework-dev、agent。比較兩個版本的表單或離線 probe 輸出。

# 實驗快照比較

在各自的 worktree 根目錄擷取快照。比較時，把[專項工具表](README.md#專項工具)中的 `$before` 和 `$after` 設為兩次擷取的輸出目錄。

## Entry 快照

當 base 和 candidate 都支援同格式，在兩側各自的根目錄和 interpreter 擷取。舊工具不存在或格式不相容時，這對快照不能直接比較，不以工具讀取錯誤當差異。依[測試規則](../tests/gui-validation.md#實驗定義的快照比較)決定何時比較，不把快照當預期結果入庫。

```bash
QT_QPA_PLATFORM=offscreen uv run --directory . --no-sync -- \
  python tools/entry_snapshot.py capture --output "$out"
```

兩側各用不同且尚未存在的 scratch 路徑，再跑 `compare`。可用 `--select` 縮到單一入口。工具透過 [Lab 組裝與註冊](../zcu_lab/README.md#lab-組裝與註冊)開表，共用[牆鐘 fixture](simulation-run.md#實驗-run-牆鐘)，不套用計時覆寫、不編譯或 Run。JPA 的合成 `J1` 與 `$jpa` 只供開表，並不表示 FTF 支援 JPA；[當時驗收](../docs/discussions/2026-12-05-entry-snapshot.md)記有補 fixture 的理由及收據範圍。

有 `summary.json` 才是完整擷取。各入口 JSON 記欄位樹、preview、cfg 或錯誤。`[inline]` 指 Convert to inline 後才可見的引用子欄位。Compare 不比 commit／dirty；回傳 0 沒有表單差異，1 有差異，2 讀取、格式或用法錯誤。差異由實作者判明是否預期。

## Probe snapshots

在 base 與 candidate 分別用同一 probe 和各自的 interpreter，呼叫 [`probe_snapshot.write_snapshot`](probe_snapshot.py)。每個 label 寫新目錄，caller 提供陣列、PNG 及 cfg、seed 等 `inputs`。指紋只涵蓋 caller 交給 writer 的輸入，不含工作樹身分。工具不選實驗，也不跑 probe。

`compare` 逐 case 比陣列的 shape、dtype、值與圖的 RGBA 像素。`--rtol`／`--atol` 只放寬浮點／複數比較；`WITHIN TOL` 表示不完全相同。Exit 0 是輸出相同或在容差內且輸入相同，1 是輸出差異或缺漏，2 是用法、讀寫或格式錯誤，3 是輸出符合但輸入不同；若兩者都不同，1 優先。仍要按[離線 probe 接縫](../lib/zcu_tools/experiment/README.md#offline-experiment-probe)判讀差異。
