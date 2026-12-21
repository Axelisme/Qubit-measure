**讀者：** lab-author。從固定的 CZ gate 選擇表單初值、掃描範圍或寫回提案。

# CZ gate

## 取得 gate

先按 [Mux 綁定驗證](README.md#mux-綁定驗證) 確認兩個 qubit 的位置，再用 [`captured_cz_gate`](cz_gate.py) 取 gate。需要 inline 範本、從 Xπ 估 gain，或要隱藏共同載波時，查該函式的 `cosine_fallback`、`gain_from_x180` 和 `hide_swept_frequency` 條件，尤其要核對誰覆寫兩支 pulse 的頻率。

## 掃描範圍

| 表單要掃什麼 | 查哪個 helper |
| --- | --- |
| 共同脈衝長度 | [`cz_duration_range`](cz_gate.py)；缺端點時分清整個包絡是 Arb，還是只有 flat-top 上下緣用 Arb。 |
| 共同載波 | [`cz_drive_frequency`、`cz_frequency_range`](cz_gate.py)；後者說明如何用 `cycles` 選擇範圍及何時無法從包絡取得長度。 |
| 兩支 pulse 的 gain 倍率 | [`cz_scale_range`](cz_gate.py) 說明滿刻度限制。 |
| 弱 probe 的頻譜 | [`cz_probe_frequency_range`、`cz_probe_gain_scale` 和 `scale_cz_gains`](cz_gate.py)。倍率只在表單，存檔保存乘過的 gain。 |

## 寫回提案

[`cz_gate_writeback_items`](cz_gate.py) 以來源 Run 的 gate 提出 `$coupler.gates.cz` 和 `$coupler.module.cz`。查該函式的 docstring 決定要替換的欄位、資產提案、初選和 note。位置、library key 與 slot 的關係見 [Two-qubit 持久名稱](../../two_qubit/README.md#two-qubit-持久名稱)。實際提交另依 [ADR-0008〈Writeback proposal 與提交〉](../../../../docs/adr/0008-cfg-editor-session.md#writeback-proposal-與提交)。
