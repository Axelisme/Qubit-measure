**讀者：** operator、framework-dev、agent。更新後 GUI 還原的 tab 少了 pulse 或 readout 設定時，查原因和要重做的事。

# 表單草稿的 module 欄位不再多包一層

GUI 關閉時把每個 tab 的草稿記在 `measure-session.json`，每個 tab 的 `input` 是一段 JSON。這次改了其中 module 與 waveform 欄位的寫法：

```text
舊  {"kind": "ref", "name": "Q1.pi_amp"}
    {"kind": "inline", "module": {"type": "pulse", "freq": 100}}
新  {"type": "ref", "name": "Q1.pi_amp"}
    {"type": "pulse", "freq": 100}
```

Waveform 的標籤欄是 `style`，引用寫成 `{"style": "ref", "name": ...}`。檔案的 `version` 仍是 1。Library、point 參數、Run 的 cfg 和分析摘要都沒有改。

## 更新後第一次開 GUI

舊草稿照常開啟，不轉換。Pulse、readout、reset、gate 和 waveform 欄位回到表單預設值；掃描、次數、參與清單等其他欄位還原。啟動訊息的 `tabs with fields reset to defaults` 列出受影響的 tab 數，log 列出欄位。按 Run 前重新選這些欄位。使用者 2026-12-29 裁定不加相容轉換。
