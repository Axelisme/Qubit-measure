---
date: 2026-12-05
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - 2026-11-23-form-ref-not-copy.md
  - 2026-11-24-swept-drive-cfg-minor.md
basis:
  repo: 55fd73d2a9a1f607667a9494716e67437cd25f50
---

# 一個 library gate 保存兩路 CZ 與 local Z

## 結論

使用者 2026-12-05 選擇新增 library 的 `gates` 分區。一筆 `gate/cz` 保存有序的兩個元件名、兩支 inline pulse 和兩個 local Z correction，由 coupler 的 `module.cz` 選用。寫回以本次 Run 的 gate 為本，只改該實驗校準的欄位。`CZGate` 對齊播放兩支 pulse，序列讀 correction 並自行推進 frame。`gates` 分區已於 2026-12-24 連同其他分組移除，由 [ADR-0072〈Library key 與 module slot〉](../adr/0072-module-boundaries.md#library-key-與-module-slot)取代；其餘裁定不變。[舊 point 重綁](../../zcu_lab/v2/two_qubit/guide.md#rebind-an-old-point)由操作員做。

## 為什麼合成一筆

原先兩支 library pulse、兩個 slot 和一筆 `ext.cz_phase` 分開。表單只有在取 correction 時才核對元件名；只接受一支 pulse 或只寫角度，下次實驗可能混用兩次校準。把資料放在 coupler 的 `ext.cz` 不用新增分區，卻不能用既有 slot、Library 編輯或 module 寫回。使用者當時考慮讓 Library 不必知道有哪些 module 分區，甚至不再分區。這次仍選暫加 `gates`，並接受[格式升到 Library 2.1](../storage-format-history/2026-12-05-cz-gate-module.md#module-library-21)。

初案允許子 pulse 引用其他 pulse key，方便共用。但 Run cfg 只記本次實驗實際使用的 pulse 設定，不留原 key；改同一 key 下的 pulse 也會改 gate 的播放內容。要保存 key 得擴 Run 記錄。使用者改選子 pulse 一律 inline，波形本身仍可引用 waveform key 或 arb 資產。表單[依原先引用慣例](2026-11-23-form-ref-not-copy.md)只引用一個 gate，試調才 Convert to inline。單一 gate 共用一個載波，取消[掃頻原先保留兩個來源載波的例外](2026-11-24-swept-drive-cfg-minor.md)。這次改欄位，依 [ADR-0063](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)升 major，不是單純擴值域的 minor。受影響的 schema 與舊欄位見[格式歷程](../storage-format-history/2026-12-05-cz-gate-module.md#實驗-cfg-schema-major)。

## 播放與 correction 怎麼分工

使用者要可播放 module，不讓各實驗都排兩線。沿用 TwoPulseReset 的共同起點和最晚結尾。使用者以 reset 校正為例，有的直接用 module，有的拆到底層 pulse；掃 CZ gate 參數也可按需選用。Gate 不自動改後續 pulse 相位，因為那是序列的 frame。使用者認為這反映當時 program／module 的限制，曾考慮由框架自動加相位，但這次先由序列處理。欄位沿用 `correction_qubit1_deg`、`correction_qubit2_deg`，不改叫 `virtual_z_qubit1_deg`、`virtual_z_qubit2_deg`；值仍是每次 CZ 後加到 frame 的角度，等於 Local Z 量到斜率的負值。

使用者同意首次建立允許 null，表示未量。改 pulse 後不清空原 correction：清空會丟掉重校的參考，也會擋 RB 和 CZ optimize。脈衝或 bias 變更後仍由操作員判斷是否適用；自動加 phase 和提醒重測均留待後續。

## 依據與範圍

單一 gate 欄位、子 pulse inline、可播放、保留 correction 和沿用欄名均為 2026-12-05 使用者取捨。通用 module metadata 會改所有 module，與 CZ 合併無依賴，使用者交另案處理。原討論未入庫。
