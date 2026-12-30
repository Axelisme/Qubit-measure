---
date: 2026-11-14
status: active
superseded_by: null
related:
  - docs/adr/0078-evolution-module-boundary.md
  - lib/zcu_tools/simulate/evolution/README.md
basis:
  - "repo base@f9ec2fe2e70418c6af2a54e8b41df603c1bdc651"
---

# common_frame 的步長成本歸 dispatch

## 結論

這次拿掉 `common_frame` kernel 的 2 ns 步長下限，改由 dispatch 按 first-order 步數把 apply 成本與其他候選比較。這次沒改當時的數值 guard；固定 family 時，通過 guard 的列不受這道載波間距的成本捷徑阻擋。分工見 [ADR-0078〈內部允許實質耦合，dispatch 擁有決策知識〉](../adr/0078-evolution-module-boundary.md#內部允許實質耦合dispatch-擁有決策知識)，這次只搬成本判斷；coherent guard 隔天才[另外收窄](2026-11-15-common-frame-coherent-narrowing.md)。現行適用域見 [Evolution README〈Kernel summary〉](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)。

## 為什麼不調低下限

O1 在 20 能階模型讓兩個 constant tone 完全重疊。外側六點的完整 density 誤差低於 `2e-3`，原 kernel 卻因步長小於 2 ns 以成本理由拒絕。相同的步長不表示一列走同樣多步；diagnostics 也把成本略過記成了數值拒絕。

調低下限可多放行部分輸入，步數上限則可反映工作量，但兩案仍由 kernel 以成本拒收。只讓 pinned family 繞過會在 kernel 增加 caller policy 的分支，預設路由仍擋住數值合格的輸入。改由 dispatch 按步數估 apply 價，保留完整 coefficient-key 的建置攤提和原 8 ns 時的價格尺度，沒有新增載波間距的有效域限制。把 RWA、風險和其他成本捷徑一起改則需另做校準，不屬本次。[數值實作](../../lib/zcu_tools/simulate/evolution/kernels/common_frame.py)與[價格實作](../../lib/zcu_tools/simulate/evolution/_common_frame_dispatch.py)分別可查兩邊責任；[選路測試](../../tests/simulate/evolution/test_common_frame_routing.py)用小型合成案例查固定 family 與預設略過的差異，不是 O1／O2 的收據。

## 當時驗到的範圍

固定場景表（`6374a1368` 時的 `tools/simulation-benchmark.md`〈Fixed scenarios, companions and reference cache〉，已刪除）可辨認 O1／O2 的原型輸入，不是以下補測的快照。以 `f9ec2fe2` 為基準，沿用 O1 的 gain 的 50、72、94、116、138、160 MHz 六列都放行；正式 O1 的 24 點在不含 `multitone_rwa` 的白名單下全由 `common_frame` 跑。O2 約 4.13 GHz 的兩個檢查點仍被數值 guard 拒絕。比較以獨立 full-Lindblad interaction-picture 解為準，兩級容差 `2e-10/2e-12` 和 `2e-12/2e-14` 的解，最大 density 差約 `1.03e-10`。正式 O1、O2 的 24 點參考先以 cache-only 核對，新增間距只求解未入快取的五點。原始精度工作檔未入庫；本文沒有記實際跑驗收的工作樹 commit。

<a id="後記"></a>

## 11-14 核對更正

初稿把 160 MHz 的 `7.92e-5` 誤作六列最大值；真正最大是 72 MHz 的 `8.248844445949352e-5`。正式 O1 固定 family 和排除 `multitone_rwa` 的兩次比較各有 24 點，最大誤差同為 `8.133469313725601e-5`。均低於 `2e-3`，但不能保證任意 gain、duration 或模型，也沒有修補既有精度矩陣的 guard-edge 超標。
