---
date: 2026-11-22
status: active
superseded_by: null
related:
  - 2026-10-14-artifact-persistence.md
  - 2026-11-22-shared-presentation-facts.md
  - 2026-11-22-two-qubit-native-axis-cutover.md
basis:
  repo:
    before_task: 85e48d392961e9d990797febc27b761ea4b30fca
    preflight_review: f50c4f4591ad1f775566c01b3f294813b6469b2f
    verified_candidate: 18214ab7cce221ee88bab411a83a67f48b7131c7
  external:
    qick: 0.2.436
---

# Amp Rabi 的 shot moments

本文記錄當時的 major 3 設計。現行保存與舊檔處置見 [Gain Amp Rabi 存檔歷程](../storage-format-history/2026-12-29-gain-amp-rabi.md)。

## 結論

傳統 Amp Rabi 保留原 complex IQ 平均，以同一批保留且已校正的 shots 算六矩。Native 同一份 grouped spec 必須有 `data`，`iq_moments` 可選；Labber 明選 `data`，維持單 log。Experiment 先驗所有要保存的 native 變數，再選 Labber 子集。

使用者 2026-11-22 要的是每點平均的標準誤，不是 reducer 或格式。Designer 同日代裁可選變數與匯出選集、校正 IQ 歸約和公開 `validate_variable`，使用者翌日追認，見[後記](#後記2026-11-23)。現行 [native 與 Labber 邊界](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)、[取數在哪裡校正 IQ](../adr/0093-acquisition-reduction-and-masks.md#選用校正後的-iq-矩)及[完成輪歸約](../adr/0093-acquisition-reduction-and-masks.md#round-在取數端歸約)分別說明三處責任。六矩的分量見 [Program README〈Reduced acquisition〉](../../lib/zcu_tools/program/README.md#reduced-acquisition)，使用者為何選 SEM 見[共用呈現規則的討論](2026-11-22-shared-presentation-facts.md)。

## 為什麼不把六矩變成必填

只存平均就無法在重開後估計 shot SEM。把矩列為必填會拒絕舊 native 檔和 mean-only workflow 產物；另加歷史 loader 或讓 caller 挑 spec 又要維護兩份映射和路由。這不同於[只有模擬檔的 two-qubit 軸名換版](2026-11-22-two-qubit-native-axis-cutover.md)。因此矩可整個缺席，存在就要驗；Labber 不匯出所有變數，也不自動切 independent，以免普通單 log reader 讀不了。

## 為什麼平均和矩要用同一批校正 shots

預設未校正的 `IQ(...)` 和舊 `signals` 零點不同。固定投影下平移不改中心化 SEM，卻會改平均；設計時用原平均 `5+7j`、兩分量各扣 `2` 說明兩種零點。配未校正矩雖可算 SEM，caller 仍要懂兩種零點；另取 raw shots 或以模擬器 compact mean 配 raw SEM，估的則是另一批平均的誤差。採 QICK 校正後一併加總，live、SNR 早停和最終結果可共用一個 slot，不另設數值精度門檻。這個 opt-in 不擴到多 tone、多 read、遮罩和 edge counting。

## 考慮過的選項與比較

### 為什麼匯出前全驗

單檔與 artifacts 都從同一 RunRecord 產出。Reader 不必驗用不到的資料；writer 若先取 Labber 子集才驗，錯軸 native 變數會因沒被選中而漏過。Experiment 重做格式檢查會讓同一結構有兩個 owner，直接匯入又會把 datafile 的私有模組變成跨 package 約定。因此 datafile 公開兩個 writer 已共用的單一 Variable 結構驗證，無 I/O，也不代表驗了整個 Container。若改在 Variable 建構時驗，會改其他 caller 的失敗時點，且陣列之後仍可變動。

## 驗證與誤差棒範圍

離線 probe 用 Amp Rabi spec 與 offset 23 的合成逐發資料，首個完成輪保留 300／1200，執行 backend 一次、raw 物化一次。Mean、矩、SEM 和早停與同批資料相符；另驗有矩和 mean-only 的 native roundtrip。用公開 Labber 匯出與普通 reader 核對單一 `data` log、Gain 和平均 IQ。從公開保存入口送合成壞軸，兩種資料輸出都拒絕，其他 artifacts 仍可保存。沒有操作真硬體；原始調查、合成資料和 probe 圖未入庫。

SEM 不含 IQ 投影方向或 fit 參數的不確定度，不拿來當 fit 權重。每點保留 shots 少於兩發，或只有平均沒有統計量，就不畫該點的棒。

## 後記（2026-11-23）

使用者追認 Native 可選變數與 Labber 選集、校正 IQ 矩，以及公開 `validate_variable` 三項代裁。
