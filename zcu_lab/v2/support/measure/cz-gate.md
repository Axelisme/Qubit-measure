**讀者：** lab-author。從固定的 CZ gate 選擇表單初值、掃描範圍或寫回提案。

# CZ gate

## 取得 gate

[`captured_cz_gate`](cz_gate.py) 核對 gate 內的元件名與 `captured_qubits` 的位置，來源為 `$coupler.module.cz`。缺 slot 時預設為必填空白；只有 `cosine_fallback=True` 才用固定 qubit 名稱與接線建立 inline gate。掃描共同載波，或表單另有共同頻率欄時，用 `hide_swept_frequency=True` 隱藏 inline 頻率欄，不改 library 引用值。`gain_from_x180=True` 讓 inline gate 的兩個 gain 各從自己的 Xπ gain ÷ √2 起步，供以 CZ 強度驅動的實驗使用；頻譜類實驗要較弱的 probe，不開。

## 掃描範圍

從 `$coupler.module.cz` 的 gate 推出掃描範圍，缺 gate 時端點留空。遇到 Arb waveform 時，長度和頻率的端點也留空。

- [`cz_duration_range`](cz_gate.py) 給共同脈衝長度：0.03 µs 到 gate 長度的 3 倍，flat-top 的起點至少比上下緣總長多 10 ns。
- [`cz_frequency_range`](cz_gate.py) 給共同頻率：以 gate 頻率為中心，左右各 `cycles` ÷ gate 長度。
- [`cz_scale_range`](cz_gate.py) 給兩個 gain 的共同倍率：0 到 1.5。較大的 |gain| 會超過滿刻度時提早停。

其餘初值也取自這個 gate：[`cz_drive_frequency`](cz_gate.py) 給共同頻率欄。頻譜類實驗用 [`cz_probe_frequency_range`](cz_gate.py) 給 gate 頻率左右固定寬度的掃描，用 [`cz_probe_gain_scale`](cz_gate.py) 給 gain 倍率的初值，再由 `scale_cz_gains` 把倍率乘進 cfg 的 gate。倍率只在表單，存檔保存乘過的 gain。

## 寫回提案

[`cz_gate_writeback_items`](cz_gate.py) 以來源 Run 的 gate 提出 `$coupler.gates.cz` 和 `$coupler.module.cz`。查該函式的 docstring 決定要替換的欄位、資產提案、初選和 note。實際提交另依 [ADR-0008〈Writeback proposal 與提交〉](../../../../docs/adr/0008-cfg-editor-session.md#writeback-proposal-與提交)。
