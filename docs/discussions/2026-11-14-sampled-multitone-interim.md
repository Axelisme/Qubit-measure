---
date: 2026-11-14
status: superseded
superseded_by:
  - docs/discussions/2026-11-18-sampled-multitone-rwa-admission.md
  - lib/zcu_tools/simulate/evolution/README.md#kernel-summary
related:
  - docs/adr/0078-evolution-module-boundary.md
  - lib/zcu_tools/simulate/evolution/README.md
basis:
  - "repo base@4afda3b4172ed98e5b9878be5bb0022c307bbe67"
---

# Sampled multitone 的過渡期拒收（已取代）

## 結論

2026-11-14，使用者選擇先把過渡期拒收入 main，sampled 修法與 constant-tone guard 各開新工作。Designer 暫停 `multitone_rwa` 與 `multitone_gate` 的 sampled-envelope 資格；前者保留不同 port、constant tone 雙音列的資格與數值實作，後者留下 family 和數值 builder 但不接任何列。使用者 11-15 追認這個終態及修改後的合併驗收方法，並要求安排優化。

過渡方案已由[成形雙音 RWA 的逐群抽查](2026-11-18-sampled-multitone-rwa-admission.md)和後來的 full-drive `multitone_gate` 放行取代。後者在 `37ad09d6c` 合入；兩者的適用域見 [Evolution README〈Kernel summary〉](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)。當時暫停不表示承諾修好後恢復。

## 暫停的範圍

Sampled multitone 的 omission proxies 是局部指標，不能證明整條 pulse sequence 的最終 complex density 最大絕對差在 `2e-3` 內。維持原資格會繼續選到尚無完整序列驗證的路徑；只留弱耦合單列則須另訂門檻及留出驗證。等修法完成才合併會延後拒收。直接刪 family 超出了暫停的裁定，把 guard 放進共用 single-tone admission 又會擴大影響。

過渡期，暫停只放在兩個 multitone guard。同一 gate key 的使用次數未到 20 或到了 20、以及使用 pinned allowlist，都仍拒收；原 19／20 次建構成本邊界要在恢復 sampled 資格時驗證。Pin 只能略過成本，不能略過數值拒絕，見 [Evolution README〈Decision graph〉的白名單與 guard 邊界](../../lib/zcu_tools/simulate/evolution/README.md#decision-graph)。原 cheap RWA 的 sampled 列失去 common-frame 價格豁免，近載波列可能改走 `common_frame`，分隔較大的列仍可走 `dop853`，沒有把所有 sampled 列強制送去 `dop853`。沒有改定價，也沒有改 constant-tone omission guard、endpoint kick 或 single-tone 共用數值規則。當時候選順序由 `simulate.evolution._multitone_dispatch` 擁有，common-frame 價格由 `simulate.evolution._common_frame_dispatch` 擁有。[步數成本討論](2026-11-14-common-frame-step-pricing.md)說明為何成本略過不寫成數值 guard。

當時 routing boundaries 驗 19／20 和 pin 仍拒收並保留 30 MHz 契約；[現行測試](../../tests/simulate/evolution/contract/test_routing_boundaries.py)驗的是接替後的路由；[Accuracy matrix](../../tests/simulate/evolution/contract/test_accuracy_matrix.py)以獨立 full-Hamiltonian Lindblad 參考解比較完整 timeline。當時既有 strict xfail 不變；暫停的 family 保留未執行狀態，不填零誤差。`multitone_gate` 去留及 STIRAP 基準為何採縮短 Gaussian 仍另案詢問。

## 11-15 追認的合併驗收

原方案採排他計時，要求完整 benchmark 的任一 workload、history mode 或 clock 慢逾 10% 就在合併前回報，不能因使用者較少跑這類序列而免驗。使用者追認改用候選收窄的單調性和公開 telemetry：當時的論證認為 guard 只收窄候選，因此 main 沒選這兩個 family 的 sampled 多音列時，選路不會變。這條推論靠的是其他候選的相對選路不變，不能單從候選確實移除就宣稱已驗；驗收計畫還要求用同一驅動作改後佐證。

以版本化設定、program 序列和 domain 分類確認四個非 overlap 工作負載不受影響。`ftf_overlap_shaped` 則擬以 `run_workload` 在 main 跑完整三個 mode，每側 19 次 acquire，含暖機；main 每次選到兩個目標 family 的列數都須為零，再用同一驅動重播改後一側佐證。這是方法，不是已完成的量測。Family 彙總相等不能充當逐列對照，非排他計時也不報正式 slowdown。若缺資料、前提不成立或兩側不一致，就先停合併並提交所需排他量測方法和時間額度。STIRAP 的本機模型未入庫，其選路和耗時推論不作合併門檻。沒有改後讀數的項目仍只是推論。

使用者同日解除 4-core 上限並重新允許排他計時；沒有一併授權特定作業，也沒重置 once／retry 額度。Gate、formatter、commit 與觀察仍須取得各自授權。原始調查與一次性研究計時未入庫。後來[分層裁定](2026-11-15-simulator-test-measurement-layering.md)退休 program → acquire benchmark，`run_workload` 僅是當時方法，不是現行入口。
