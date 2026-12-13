---
date: 2026-12-07
status: rejected
commit: 8c01ee826
modules:
  - lib/zcu_tools/simulate/evolution/kernels/gate_cache.py
discussion: ../discussions/2026-11-13-family-dominance-within-tolerance.md
superseded_by: null
---

# 長序列 shaped gate 的相位插值快取（`gate_cache`）

**讀者：** framework-dev、agent。記錄為 RB 這類長序列設計的 `gate_cache` 實測被其他 family 支配、決定刪除的經過。

## 核心思路

RB 這類序列重複同一組 shaped gate。`gate_cache` 想省掉每個 gate 重算閉系統傳播子：在 16 個相位節點上算好 gate 的閉系統傳播子，以 Fourier 係數插值任意相位，gate 之間穿插 secular 耗散的 Strang 半步。同一 gate key 的係數可跨 evolve 重用。

## 實測

量測 commit `5d54864c8`，用 `tools.family_pareto` 在 Colab CPU VM 上量，每點跑完整 `Engine.evolve` 序列，合格門檻是完整序列最終 density 誤差 `2e-3`。原始工作檔未入庫，下表的數字取自當時的彙總。表列 wall 秒中位數。

| 場景 | Family | 最大 density 誤差 | 首次 | 清 history | 保留 history |
| --- | --- | ---: | ---: | ---: | ---: |
| A（`gain_sweep`） | `gate_cache` | 3.292e-7 | 1302.344 | 1303.115 | 1300.102 |
| A | `period_table` | 4.228e-6 | 69.483 | 43.944 | 51.499 |
| A | `shaped_sambe` | 5.567e-5 | 0.594 | 0.587 | 0.590 |
| S-long | `gate_cache` | 8.259e-5 | 325.581 | 未量 | 319.916 |
| S-long | `period_table` | 5.750e-6 | 13.700 | 13.354 | 13.479 |
| S-long | `shaped_sambe` | 1.602e-5 | 0.771 | 0.770 | 0.759 |

S-long 把 S 的高斯 X、Y、−X、−Y 前綴重複到 50、100、200 個 gate，共三點，gate 長 100 ns、sigma 20 ns、gain .1，模型是 single fluxonium。計時是三點合計。`gate_cache` 的首次與保留 history 各一個樣本；其餘多為五個樣本。A 的清 history 是補量：兩次不計時 warmup 後取五個計時樣本。S-long 的 `gate_cache` 首次超過 60 s，工具照規則跳過清 history，沒有補量。

全部 15 個場景中，`gate_cache` 合格的有 4 個，都被 `shaped_sambe` 與 `period_table` 支配，沒有只剩它一個候選的場景。先前用舊輸入得到的支配結論見[容許誤差內的 family 支配](../discussions/2026-11-13-family-dominance-within-tolerance.md)；兩次輸入不同，不比較耗時。

## 為何否決

在它設計要處理的長序列上，`gate_cache` 反而最慢。S-long 首次 wall 比 `period_table` 慢約 24 倍，比 `shaped_sambe` 慢約 420 倍。保留 history 讓快取重用時，S-long 只從 325.581 s 降到 319.916 s，少 1.7%；快取省下的工作很少，時間花在每個 gate key 的相位節點準備。三者都在精度門檻內，沒有為精度保留它的理由。

使用者 2026-12-07 裁定刪除，不遷到共用 bath owner。刪除在其餘 family 遷移到共用 bath owner 前獨立執行。

## 留下的線索

- 只量到 200 個 gate。保留 history 幾乎不降，表示每多一個 gate 的成本不低於 `shaped_sambe`，序列再長也不預期反超。這是推論，未實測。
- 長序列 shaped gate 的重用，現由 `shaped_sambe` 與 `period_table` 承擔。要重新嘗試 gate 級快取，先證明快取命中能降低每個 gate 的成本（保留 history 對首次的比值），再比完整序列。
