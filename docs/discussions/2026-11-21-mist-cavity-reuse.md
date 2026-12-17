---
date: 2026-11-21
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
basis:
  - "本 repo main 0fb47e36f，加上 mist-cavity-reuse 的落地候選 767c478b"
---

# MIST 腔場重用：ADC 擁有 flat span 的結果

## 結論

2026-11-21，designer 在不 push、不操作真實硬體的授權下決定讓 ADC 既有 memo 同時收錄 flat span 的二階矩與各 state 端點場，使用者同日追認。FTF 照舊選態、建 Stark／dephasing shift、把場傳給下一段，不組 ADC 的 key。主分支選擇和 shaped／callable 求解未加入 memo。

當時只放寬 MIST。後續[projective 共用的裁決與 MIST 容量對照](2026-11-21-projective-span-reuse.md)才讓 projective 共用合併解，並調整 FTF 的 composition 容量。這裡的 64 MiB 是當時兩種 ADC 產品的合計，不是後續 FTF 容量。

## 問題

在原表的完整 `mist/flux_dep` Run（比對版本與條件列在〈結果〉），光讀出經過 246.1 s。此估算仍用整個 Run 的 3 分鐘目標；[同日改用的核心耗時口徑](2026-11-21-simulator-core-time.md)不能用這張表回判。定位結果：

- 既有的 `CavityAverageCache` 在 40,804 次查詢中零命中。key 含 pulse 振幅，而 probe 開始前的兩段 span 在不同 gain 下振幅不同，但這些 pulse 在 span 結束前都還沒作用。
- 不比對這種 solver 讀不到的振幅時，二階矩、端點場與 `SegmentShift` 各有 20,200 次可重用。
- 當時估計只重用二階矩最多能省下讀出耗時的 37.88%。若其他部分不變，整趟 Run 要進 180 秒，須省讀出的 41.25%。所以端點場也必須能重用。

ADC 公開的入口只有平均值，FTF 沒辦法在不複製 ADC 規則的情況下判斷兩段 span 是否等價。

## 考慮過的選項與比較

- **A：ADC 給一個 opaque 的等價 key，FTF 在自己的 composition 內重用整段 span 的產物**（平均值、端點場、shift）。ADC 的 memo 契約不用改，但ADC 和 FTF 會各存一份同樣的 ADC 數值，違反單一 owner 規則，兩份合計也沒有記憶體上限，因此未採用。
- **A′：ADC 擁有 flat span 結果的重用**（採用）。ADC 的單一 owner 在一次求解中記下二階矩和所有 state 的端點場：
  - key 由 ADC 定義，只忽略 span 結束前都未作用的 pulse 振幅，只在初始時間等於 span 起點時收錄；
  - 兩種產品合計 64 MiB，滿額不收錄、不逐出；
  - 壽命與清理沿用既有的一次 acquire composition。

  FTF 只做自己的 chi、選態和 shift。
- **B：只讓既有的二階矩 memo 命中。** 改動最小，但毛上限 37.88% 低於門檻。
- **C：FTF 自己組 ADC 的 key。** FTF 要懂 ADC 的時間邊界、carrier 與切段規則，兩處日後可能不一致。

審查另指出「全段 flat、span 結束前沒有作用中的 drive」只是 guard，不能當完整等價證明。精確鍵判斷結果能否重用；由 ADC 單獨保留 ADC 結果才避免兩層各存一份。

## 先例與立場

- 使用者 2026-10-21 的 [ADR-0078〈算法內聚，共用數值有單一 owner〉的現行條文](../adr/0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner) 裁決：
  - 遵循的部分：ADC 擁有、lossless key、64 MiB 上限、一次 composition 的壽命、FTF 不組 key、主分支選擇與 shaped 路徑不進 memo。
  - 放寬的部分：「末態場不進 memo」只放寬到 ADC 自己算出的各 state 端點場。
  - 理由：單一 owner、精確鍵、有界容量與一次 composition 的限制不變；舊 ADR 沒有單獨說明為什麼排除端點場，只重用二階矩又達不到門檻。
- 當時依 ADR-0078〈先保證正確，再優化瓶頸〉，驗收要求重用前後的同 seed 輸出一致。現行 ADR 已更新驗收與兩路容量，不是當時條文的快照。[ADC 的 flat span 數值契約](../../lib/zcu_tools/simulate/adc/README.md)仍可查精確鍵、拒收和滿額行為。

## 結果

原表與落地候選各按當時正常參數量一個完整 `mist/flux_dep` Run（seed 123、101 bias × 101 gain、1000 reps × 10 rounds）。候選 `767c478b` 為 clean commit、CPU 0–7 排他，9 份 fixture hash 與原表相同。工作基準為 `0fb47e36f`；本文沒有記原表的執行 commit。

| 秒 | 原表 | 落地候選 |
| --- | ---: | ---: |
| 整個 Run | 281.5087 | 163.3068 |
| Readout | 246.1067 | 127.2003 |
| Evolve | 25.1233 | 25.5915 |

兩次 Run 在不同 commit 上，差異不能全部歸因於快取。審查時補了兩處。第一，不同的實際 carrier 以數值型別與位元編碼分成不同的 key，不會誤命中；它們照常收錄。第二，窄精度時間讓 ringdown 端點不同、無法證明等價時，照舊分別求解、不收錄。

## 留下的問題

- 只在 FTF 模擬器上量測，沒有接硬體。
- 若之後 `SegmentShift` 的建構成為顯著成本，再另外量測，決定 FTF 要不要在自己的 composition 內重用。
