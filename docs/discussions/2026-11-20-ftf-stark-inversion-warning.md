---
date: 2026-11-20
status: active
superseded_by: null
related:
  - lib/zcu_tools/simulators/ftf/environment/README.md
  - lib/zcu_tools/simulate/evolution/README.md
  - docs/adr/0078-evolution-module-boundary.md
basis:
  - "repo@f375b9421：cavity-drive Stark shift 讓相鄰態能量反轉時，FTF 以 point／segment 指名的錯誤停止 run"
  - "使用者 2026-11-19 的裁決與 2026-11-20 的代裁授權；原始工作紀錄未入庫，必要原話與結論寫在正文"
---

# FTF cavity Stark 反轉：從報錯改成警告

## 結論

2026-11-19，使用者決定當 cavity drive 的 Stark 位移讓相鄰態反轉時，若原色散模型仍能算，就照算並警告，不重排態。實作確認 driven microwave 與 projective read 都可完成，所以沒有保留報錯。[ADR-0078〈模擬器不替使用者擋實驗參數〉](../adr/0078-evolution-module-boundary.md)記先例與適用界線。

## 為什麼不擋

當時讀出 gain 設為合法的 0.05，整個 FTF Run 以 `cavity-drive Stark shift reverses energy ordering; outside dispersive model validity` 失敗。使用者在 2026-11-15 問：「實驗參數設置不當就會發生的問題為什麼模擬器要擋？」當時的規則是給結果並警告，只有契約外輸入或數值 guard 才拒絕。如果反轉後模型確實沒有定義，原提案會保留錯誤並補上限；這裡兩條路徑仍有定義，只是結果超出模型適用範圍。重排態會改物理模型，不屬本次修正。

## 兩個呼叫點的上限

使用者在 2026-11-20 授權代裁設計細節。Designer 決定各層報自己看得到的量。FTF 知道設定的 cavity drive gain；多個 cavity pulse 與 ringdown 疊加時沒有唯一單一 pulse 的上限，所以固定 gain 比例與觀察到的腔場歷程，取各受影響 segment 最嚴格的共同縮放上限。一次 acquire 每組反轉只發一次 `UserWarning`，列出首個 point／segment、受影響總點與段數。跨輪或投影又遇到同一 segment 不重計。

單獨呼叫 Engine 只知道 segment 的 Stark 位移，因此報 GHz 的 Stark 差值上限。色散模型不包含量測引起的躍遷或 MIST，超過上限只標示範圍，不修正輸出。現行 FTF 警告的欄位、計數與 gain 倍率見 [FTF cavity drives](../../lib/zcu_tools/simulators/ftf/environment/README.md#cavity-drives)，獨立 Engine 的差值解讀見 [Evolution 的 Stark 診斷介面](../../lib/zcu_tools/simulate/evolution/README.md#public-entry-points)。原始工作紀錄未入庫。
