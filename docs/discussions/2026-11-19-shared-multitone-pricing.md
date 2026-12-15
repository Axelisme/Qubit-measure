---
date: 2026-11-19
status: active
superseded_by: null
related:
  - docs/adr/0078-evolution-module-boundary.md
  - lib/zcu_tools/simulate/evolution/README.md
  - docs/discussions/2026-11-18-sampled-multitone-rwa-admission.md
  - docs/discussions/2026-11-18-gate-direct-duration-price.md
basis:
  - "full-drive gate lane@0e28cba81de800a7d53e93da02f4bfeda71d753f"
  - "sampled RWA main@ea668f77cd2b8e654808d457b0fb767004c6535c"
---

# 成形雙 tone 的共同選路

## 結論

Designer 選擇讓 dispatch 在成形雙音列的 gate 與 sampled RWA 候選可能重疊、且原路由不是合格 GPU 波次時，用群總 CPU 秒決定先驗哪個方案。比較包括 RWA 抽查與播放、gate 建構與播放，以及不用兩者的原路由。這次沒改 solver、數值門檻或輸出契約，並非驗到所有列的數值逐位相同。[Evolution README〈Decision graph〉](../../lib/zcu_tools/simulate/evolution/README.md#decision-graph)可查現行重疊條件、原路由和重核之後的回退分支。

## 為什麼攤提後還要重核

原 gate 按本次 evolve 中同 key 的使用次數攤建構成本；sampled RWA 按振幅群攤抽查，再和 worker 並行估價或合格 GPU 波次比較。兩套價格沒排在一起，先跑的 guard 取決於接合位置。RWA 的抽查不能跨實際載波相位重用；gate 用 Fourier 播放吸收相位差，key 不含相位。因此同一 gate key 可讓多個相位群連同不入群的列共用一次冷建構。

方案先按群分攤，再驗證選了 RWA 的群，最後用仍需 gate 的列數重核是否回本。舉例，假設建構同一 key 要 40 秒，兩個相位群各用 50 次，原路由每次 0.5 秒，不計 gate 播放。兩群都走 gate 時付 40 秒，比原路由 50 秒少 10 秒；一群改走 RWA 後，另一群走原路由只要 25 秒，不該獨付那筆建構。

探針通常比建構便宜，但固定先驗其中一方時，價格或重用量一變就可能白付 guard。每群都算整份建構會丟掉跨群重用；只分攤不重核會把已改走 RWA 的群所分到的成本留給剩下的使用者。把共用 key 的多群合成最佳化問題則要搜尋各群的混合配置並另定局部拒收規則，既有量測沒有這類工作負載。也沒有對所有 sampled 群改用 CPU 秒：那會動到已驗收、沒有 gate 候選的路徑，且不能直接拿 CPU 秒和 GPU 牆鐘相比。

## 裁定範圍與證據

使用者 2026-11-18 在[放行 sampled RWA 的討論](2026-11-18-sampled-multitone-rwa-admission.md)把 family 納入和變種選擇交給 designer，並接受快場景略慢來換慢場景大幅加速。分攤與重核是 designer 據此選的做法，不是使用者另行指定的公式。它保留原 RWA 的逐群探針、[gate 的 CPU 對照估價](2026-11-18-gate-direct-duration-price.md)以及原數值 guard。白名單排除的 family 不參加比較；單一 pin 只跳過價格，不跳過 guard。責任分工見 [ADR-0078〈內部允許實質耦合，dispatch 擁有決策知識〉](../adr/0078-evolution-module-boundary.md#內部允許實質耦合dispatch-擁有決策知識)。

<a id="留下的問題"></a>

共用比較可能使短場景多付一次 RWA 探針。當時用既有正式場景核對逐列選路，沒有把查詢時間當整條序列的速度，也未建立 CPU gate 和 GPU 共用的估價。[路由契約測試](../../tests/simulate/evolution/contract/test_shared_multitone_routing.py)用合成雙音驗證先驗次序、拒收回退與跨群重核；[`_shared_multitone_dispatch.py`](../../lib/zcu_tools/simulate/evolution/_shared_multitone_dispatch.py)可查價格交接，[kernel README](../../lib/zcu_tools/simulate/evolution/kernels/README.md)可查 RWA 探針和 gate 檢查的區別。原決策調查未入庫。
