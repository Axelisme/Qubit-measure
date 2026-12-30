**讀者：** framework-dev、agent。重建舊的模擬器計時報表或比較不同版本時使用。

# 模擬器暖跑合併為 warm

2026-12-24，`a180b9af7` 合併暖跑模式，`a2e46cae7` 更新完整矩陣與配對工具的版本。Gate 只用本次演化的列數估價，暖跑不再區分清除或保留用量帳本。

| 資料 | 識別與處理 |
| --- | --- |
| 完整 Family Pareto 矩陣 | `schema_version: 2`。有量測的列各有 `first_evolve` 和 `warm`。新版 renderer 拒讀版本 1。用產生舊矩陣的版本重建報表；改名前最後的基線為 `0aee7bc53`。 |
| 單場景摘要 | 仍為 `schema_version: 1`，按模式名稱存值。舊 JSON 與 Markdown 保持原樣。比較工具只對同名模式算差值，不把 `warm_clear_history` 或 `warm_retain_history` 對應到 `warm`。若需要可比的暖跑時間，請重新量測。 |
| Paired benchmark | Controller 與兩個 child 的 `protocol_version` 從 2 改為 3。舊 child 不接受新的暖跑名稱。報表的 `schema_version` 仍為 1。 |

2026-12-30 起，兩個工具都由 [`compare_algorithms`](2026-12-30-compare-algorithms.md) 取代。
