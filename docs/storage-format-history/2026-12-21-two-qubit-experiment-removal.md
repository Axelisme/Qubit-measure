**讀者：** operator、lab-author、framework-dev、agent。依存檔 tag 辨認 2026-12-21 移除的六個雙比特實驗，並查為什麼打不開。

# 移除六個雙比特實驗

GUI 不再開啟或分析下列實驗的存檔：

| 實驗 | 檔案中的 tag | 接手的實驗 |
| --- | --- | --- |
| Joint readout | `two_qubit/joint_readout` | [Two-qubit single-shot GE](../../zcu_lab/v2/two_qubit/singleshot_ge/guide.md) |
| CZ optimize | `two_qubit/cz_optimize/fourier-v2` | 無 |
| Heralded CZ optimize | `heralded/cz_optimize/fourier-v2` | 無 |
| Heralded Idle ZZ | `heralded/idle_zz` | [Idle ZZ](../../zcu_lab/v2/two_qubit/idle_zz/guide.md) |
| Heralded Chevron | `heralded/chevron` | [Chevron](../../zcu_lab/v2/two_qubit/chevron/guide.md) |
| Heralded CZ amplitude | `heralded/cz_amplitude` | [CZ amplitude](../../zcu_lab/v2/two_qubit/cz_amplitude/guide.md) |

這些實驗只有模擬資料。使用者 2026-12-21 裁定不支援舊檔，所以沒有相容讀取，也不轉檔。既有檔案不動。

[離線 Storage migration](../../migrations/storage_migration/README.md#native-歷史證據) 不再宣告 Joint readout，fluxonium 與 transmon 的 mapping revision 分別升到 `1.40`、`1.41`。不續跑舊版 mapping 的 manifest。
