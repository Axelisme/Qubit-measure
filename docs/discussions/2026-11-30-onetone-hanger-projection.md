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

2026-11-30，使用者只讓 `onetone/freq` 的預設 hanger 條件改用複數投影擬合，也要求還原原本的分析圖格式。[One pole 操作指南](../../zcu_lab/v2/onetone/freq/guide.md#use-the-one-pole-fit)說明現行圖面和寫回條件。共振可解析時仍可提議寫回中心與線寬，不因電延遲分支分不開就一起丟掉；等距 alias、非等距分支分不開或與 seed 衝突時，不提議 delay 校準。

## 問題

One-tone 掃描量的是讀出共振附近的複數 IQ。電延遲沿頻率轉動 IQ 相位；舊 hanger 擬合先用扣 delay 後的圓度挑初值，再按複數殘差精修。有振幅背景時，圓度選到的初值不一定能把 IQ 擬合得好，兩步並沒有比較同一個模型。
以 `c355ced8b` 重播九筆已保存的 IQ，舊路徑有三筆到 10,000 次評估仍未收斂。
資料包括兩筆硬體掃描和七筆模擬掃描，不用保存的 fit 當 seed。這組比較沒有已知的實機真值。

## 選項與取捨

只把相位參考移到掃頻中央可降低數值敏感度，卻曾收斂到約 4946 MHz 的線寬，該掃描窗只有約 20 MHz。
變量投影在每組非線性參數下直接解兩個複係數，初值排名與精修因此比較同一個複數模型。當時在 `c355ced8b` 上，
同九筆輸入的條件式重啟 prototype 中位耗時為 9.43 ms，固定三次精修為 16.12 ms。
各筆各跑九次，再比較每筆中位數的中位數，不含讀檔與繪圖。

## 未採用

一律只精修一次會漏掉有微小頻率擾動的近等距反例。該反例有四個近等價 delay，中心與線寬仍一致。
一律精修三次也沒有改善這九筆保存資料。只有解的支持不足或存在接近的候選時才重啟。
使用者把切換限在明選 hanger、delay 自由擬合、振幅斜率開且二次相位關的 `onetone/freq`；固定 delay、Auto 選模、Transmission 和其餘背景組合都沿用舊法。[One-tone 預設與 Python 選項](../../zcu_lab/v2/onetone/README.md#freq-的-hanger-初值與-delay)列出切換條件與兩個入口的預設差異。

## 留下的問題

這批比較不能界定雙峰或其他背景失配的誤判率。掃頻窗與殘差門檻先攔下已知反例；
需要更多實測資料才能估計其適用範圍。搜尋到的分支也不等於實機已驗證的 cable delay。

## 依據

原始 IQ 與原型診斷未入庫。[hanger 數值入口](../../lib/zcu_tools/analysis/fitting/README.md#hanger-投影擬合)列擬合輸入、失敗條件與分支診斷的回傳。當時由數值工具判定分支，實驗負責呈現與寫回，不重做數值判斷。一般分工見 [ADR-0085](../adr/0085-numerical-fitting-owners.md#實驗保留的責任)〈實驗保留的責任〉。
