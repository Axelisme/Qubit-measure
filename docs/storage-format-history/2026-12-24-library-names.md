**讀者：** operator、lab-author、framework-dev、agent。辨識 module library 3.0，升級既有的 entry，確認舊 Run 還能做什麼。

# Module library 3.0：條目只用元件和名稱

2026-12-24 起，library 條目的 key 由 `Q1.pulses.pi_amp` 改成 `Q1.pi_amp`。種類看條目自己的 `type` 或 `style`。理由見 [ADR-0072〈Library key 與 module slot〉](../adr/0072-module-boundaries.md#library-key-與-module-slot)。

```yaml
# 2.1                                      # 3.0
components:                                components:
  Q1:                                        Q1:
    pulses:                                    pi_amp: {type: pulse, waveform: Q1.flat, ...}
      pi_amp: {type: pulse,                    flat: {style: const, length: 0.1}
               waveform: Q1.waveforms.flat, ...}
    waveforms:
      flat: {style: const, length: 0.1}
```

條目內容的欄位不變。跟著改寫法的是引用：條目裡的 `waveform`、`pulse_cfg`、`readout` 等欄位，以及 `parameters.yaml` 的 module slot，例如 `x180: Q1.pi_amp`。同一元件的 module 和 waveform 現在共用名稱，不能同名。

## 既有的 entry

現行程式不開 2.x 的 `library.yaml`，`VersionError` 附註指向遷移指南。用歷史 checkout 的[離線工具](../../migrations/README.md#ungroup-library-entries)一次升級一個 entry，包括 global 與所有 point。Runtime 也不再處理 2.0 檔的頂層 `provenance`，工具升級時會移除它。

舊程式不能開 3.0 檔。要用舊程式，先從工具列出的備份還原 `library.yaml` 和 `parameters.yaml`。

## 舊 Run

Run 檔存有當時的 library 快照，不轉換。舊檔仍可 Load、看圖和分析。需要讀那份 library 的表單欄位會報錯。寫回提案只要有一筆要讀它，那次分析就整批不提供提案，寫回區顯示原因；整批不提供是 designer 代裁，使用者 2026-12-24 追認。這兩件事要用存檔當時的程式版本做。

## 手寫的 key

Notebook 與 recipe 的副本、GUI 記住的草稿可能還寫著 `Q1.pulses.pi_amp`。工具不改這些內容，自己把中間那段刪掉，或在表單重新選條目。

讀 `$qubit.pulses.pi_amp.gain` 這種運算式不再支援，改寫成 `$qubit.module.x180.gain`。
