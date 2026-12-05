**讀者：** operator、lab-author、framework-dev、agent。依存檔標籤辨認退役的舊讀出鏈實驗，並找回可讀取舊檔的版本。

# 舊讀出鏈實驗退役

自 `9df52f164` 起，GUI 不再開啟或重新分析下列實驗的舊存檔：

| 實驗 | 檔案中的 tag |
| --- | --- |
| 循環式讀出鏈 | `chain/amp_rabi`、`chain/len_rabi`、`chain/t1`、`chain/t2echo`、`chain/t2ramsey` |
| Two-tone 讀出鏈掃頻 | `twotone/chain` |
| 熱鏈評分調參 | `twotone/ro_optimize/chain_freq`、`twotone/ro_optimize/chain_length`、`twotone/ro_optimize/chain_power` |
| Rπ 評分調參 | `twotone/ro_optimize/rpi_freq`、`twotone/ro_optimize/rpi_length`、`twotone/ro_optimize/rpi_power` |

不改原檔，也不轉成新的 T1 讀出鏈或讀出調參格式。需要讀取時，用
`git worktree add --detach <path> f38c8a925` 取回刪除前的版本，離線開啟。
刪除範圍與不保留相容層的理由見[刪除舊讀出鏈原型](../discussions/2026-12-03-remove-old-readout-chain.md)。
