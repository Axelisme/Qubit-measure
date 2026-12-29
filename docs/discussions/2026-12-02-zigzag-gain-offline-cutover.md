---
date: 2026-12-02
status: active
superseded_by: null
related:
  - 2026-11-14-lab-dependency-boundary.md
  - 2026-11-22-two-qubit-native-axis-cutover.md
basis:
  repo: c36073b64ab79a2a7d49e588cc498f3d6caa8c3d
  external: null
---

# 舊 Zigzag gain 離線另存

## 結論

使用者 2026-12-02 指定辨識順序：先確認實驗家族，再驗資料版面，最後才看 cfg。當時的預覽遇到 cfg 不能解碼，仍列出已辨識的家族和版面，但不據此聲稱已核對實際座標。後續的[容器選讀](2026-12-02-native-sweep-identity-and-selective-read.md)可獨立核對 IQ 和座標。只有 gain 有唯一證據，且另存結果能由當時的現行 Load 開啟，工具才另存。輸入家族與 cfg 證據見 [migrations〈舊 Zigzag gain → Native〉](../../migrations/README.md#legacy-zigzag-gain-to-native)。

## 為什麼不能只換 tag

舊 `twotone/ge/zigzag_sweep` 的 gain、freq、length 共用 tag 和 `Sweep value` 軸名，writer 另寫入 `signals.T`，與新 gain 的軸序相反。先看 tag 和兩軸版面，只有共用 tag 不夠時才看歷史 cfg 的 `sweep`。檔名、座標範圍、length 或 freq 的證據都不能替代 gain 證據。

- 先跑完整 Load 會讓壞 cfg 遮住可辨識的 IQ 和座標。用現行預設補 cfg 又會把新設定冒充歷史設定。可保留的 envelope 照存，依 [ADR-0063〈歷史 Load 與 cfg 版本〉](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)區分有效資料和不可用的具體 cfg。
- 不在 GUI／Notebook 加舊 tag alias 或 fallback，因為共用 tag 不能選 adapter，正常讀檔也不應負責歷史版面。Zigzag 有實機歷史檔，不採[只有模擬測試檔才直接切換](2026-11-22-two-qubit-native-axis-cutover.md)的取捨。
- 盤點的檔都叫 `data.h5`，不能平鋪另存。用檔內 `run_id` 分目錄，身分重複或目的衝突先停。只接 Container 3.x，保留未知內容；按實際 gain 宣告驗目的格式，不重造另一份現行定義或改容器 major。

## 範圍與依據

Git `e349e3688` 可查舊 writer 的三種掃描與轉置。實檔預檢確認可保留複數 IQ、gain 座標、cfg 文件，只需換軸並把已驗可整數化的次數轉成 int64。盤點及預檢工作檔未入庫。不轉 freq、length、其他同 tag 版面或 T1 tone sweep，不修 cfg、原檔或歷史 ledger；不接續既有 storage migration manifest，也不重建歷史 ledger。轉換工具已退役。當時的軸序與發布條件見 `c8cde6520:migrations/zigzag-gain.md`，現行處置見[遷移基準](../storage-format-history/2026-12-30-migration-baseline.md)。
