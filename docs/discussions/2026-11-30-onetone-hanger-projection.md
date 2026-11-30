---
date: 2026-11-30
status: active
superseded_by: null
related:
  - ../../lib/zcu_tools/analysis/fitting/README.md
  - ../../zcu_lab/v2/onetone/README.md
  - ../../zcu_lab/v2/onetone/freq/guide.md
  - ../adr/0085-numerical-fitting-owners.md
basis:
  repo_commit: c355ced8b5438ea2fe491904937626bb05fbba7b
  external_sources: none
---

# 預設 hanger 的複數投影擬合

## 結論

只讓 `onetone/freq` 的預設 hanger 條件選用投影擬合。擬合與分支證據留在
[數值 owner](../../lib/zcu_tools/analysis/fitting/README.md#hanger-投影擬合)，呈現與寫回留在實驗。
等距 alias、未區分的非等距分支或與 seed 衝突，都不提議 delay 校準。可解析的共振仍可提議中心與線寬。
這遵循 ADR-0085 的擬合 owner 原則，不讓 lab 重做數值判定。

## 問題

舊 hanger 拿去 delay 後的圓度挑初值，再用複數殘差精修。圓度不衡量振幅背景下的同一個模型。
以 `c355ced8b` 重播九筆已保存的 IQ，舊路徑有三筆到 10,000 次評估仍未收斂。
資料包括兩筆硬體掃描和七筆模擬掃描，不用保存的 fit 當 seed。這組比較沒有已知的實機真值。

## 選項與取捨

只把相位參考移到掃頻中央可降低數值敏感度，卻曾收斂到約 4946 MHz 的線寬，該掃描窗只有約 20 MHz。
變量投影直接解兩個複係數，讓初值排名與精修使用同一模型。當時在 `c355ced8b` 上，
同九筆輸入的條件式重啟 prototype 中位耗時為 9.43 ms，固定三次精修為 16.12 ms。
各筆各跑九次，再比較每筆中位數的中位數，不含讀檔與繪圖。

## 未採用

一律只精修一次會漏掉有微小頻率擾動的近等距反例。該反例有四個近等價 delay，中心與線寬仍一致。
一律精修三次也沒有改善這九筆保存資料。只有解的支持不足或存在接近的候選時才重啟。
固定 delay、Auto 選模、Transmission、關振幅斜率和開二次相位不切換算法。

## 留下的問題

這批比較不能界定雙峰或其他背景失配的誤判率。掃頻窗與殘差門檻先攔下已知反例；
需要更多實測資料才能估計其適用範圍。搜尋到的分支也不等於實機已驗證的 cable delay。

## 依據

原始 IQ 資料與 prototype 診斷未入庫。2026-11-30，使用者要求「好，那就照這樣實作，也請你還原我原本的onetone/freq分析圖格式」，並以「可以」確認範圍與接縫。
