---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../adr/0084-simulation-integer-time-base.md
basis:
  investigation_commit: ffd2a0c6ccb12e3f4cb9de0a7094e246aca237e6
  external_sources: none
---

# FTF sampled RWA 探針的快取壽命

## 結論

2026-11-23，使用者採用一次 FTF preparation 內的精確探針快取。它只在輸入完全相同時重用 [sampled multitone RWA 探針](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)的結果：最大 density 差與是否通過。每次 evolve 分別選路、記用量、演化及發佈 capture，即使兩點的物理 span 相同也不合併用量。

這次僅放寬 [ADR-0078〈損耗漂移下的結構與 preparation lifetime〉](../adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime) 對 sampled guard 證明跨 evolve 的限制。Engine 不持久保存 memo，FTF 在 preparation 完成、取消或失敗時便丟棄。現行快取的歸屬與重用條件見 [Evolution 的 WorkPlan 與快取說明](../../lib/zcu_tools/simulate/evolution/README.md#workplan-and-cache-ownership)。不存完整結果或損耗相關 payload。依賴方向與整數時基、相位換算不變，分別見 [ADR-0072〈模擬器是封閉的子模組〉](../adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)與 [ADR-0084〈時間契約〉](../adr/0084-simulation-integer-time-base.md#時間契約)。

## 問題

在 `ffd2a0c6` 的兩次 warm profile，各跑一次 `two_qubit/chevron` 四點離線 Run。輸入是 gg herald、2×2 頻率和長度掃描（5795–5805.5 MHz、0.06–0.10 µs）、reps=100、rounds=1、seed=123、24 retained levels、投影門檻 `1e-5`、`time_scale=0`。兩次都用 CPU、單一 native/Numba thread、非排他，worker 分別為 1 和 7。下列是每次四點 Run 的 呼叫執行緒的 CPU 秒數總和，不是牆鐘。

- `_spot_check` 各用 176.36／180.77 s。1 worker 時，full-drive DOP853 參考積分佔 175.29 s，production DOP853 apply 另用 86.92 s。
- 128 次探針全拒收，逐列比模型、損耗、geometry 與控制內容後只得 48 組不同輸入。80 次重算各花 107.8／117.7 s。原 prepare key 沒有涵蓋 shifted model 與損耗，不能直接拿來判同。

## 為什麼不記住「同類拒收」

精確 memo 只省相同輸入的積分，不更改門檻、選路或記帳。若放寬成同類拒收，就會略過原本能通過的列。若連拒數次就停，掃描前段全拒、後段可放行時會失去後段 RWA 加速。不改能省維護快取，但會保留已量到的 80 次重工。使用者以可維護性與速度為取捨。這次沒有把 [ADR-0078 的一般成本上限](../adr/0078-evolution-module-boundary.md#內部允許實質耦合dispatch-擁有決策知識)另做成這個 guard 的斷路器或積分上限。

不同輸入仍要各自積分。如果快取之後還觀察到某場景的 guard 成本高於 production，再靠該場景的證據決定。原始量測及裁決工作檔未入庫。
