---
date: 2026-11-23
status: superseded
superseded_by: 2026-11-23-cz-optimize-labber-selection.md
related:
  - 2026-10-14-artifact-persistence.md
basis:
  repo: 5fff715cd7acca2a099f4152a53cf5f42fefbfba
  external: null
---

# Labber scalar 匯出的索引軸

## 結論

Designer 當時未經使用者覆核，先替 Labber 的無軸 scalar 加一個無單位索引軸，唯一座標是 0，每個加軸的變數記一筆警告。只在 Labber 匯出加軸，不改原容器；Native 仍是無軸 scalar。使用者 2026-11-23 [撤回索引軸，改選 CZ 要匯出的變數](2026-11-23-cz-optimize-labber-selection.md)，writer 恢復拒絕無軸變數。

## 為什麼曾經加一點軸

CZ 最佳化的 `duration` 沒有 step axis。Save All 已寫成 `data.h5`，Labber writer 卻拒絕匯出，因此 Save All 回報部分成功。索引軸沿用已有的單點網格，不假造物理座標，也不改既有 reader：它照常讀回一個樣本和該軸。Common layout 仍要求共用網格，不會自動切換版式。

只留 Native 或在匯出略過 scalar，Log Browser 就看不到操作員要匯出的值。放寬 reader 則會改讀檔契約，也不能替現成 Labber 工具補出 step axis。這次只以 repo 的公開 reader 核對，未操作外部 Log Browser。原保存回報未入庫；Native 正本的分工見 [ADR-0063](../adr/0063-persistence-ownership.md#保存目的與-owner)，現行 writer 的 step axis 限制見 [datafile README〈`write_labber` 與 `encode_labber_comment`〉](../../lib/zcu_tools/datafile/README.md#write_labber-與-encode_labber_comment)。
