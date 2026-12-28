---
date: 2026-11-20
status: active
superseded_by: null
related:
  - 2026-11-02-herald-transfer-matrix.md
  - 2026-10-29-heralding-post-selection.md
basis:
  repo:
    main: 2b76fe05f
---

# T1 二階矩實驗以 t1_cov 恢復

## 結論

2026-11-20，使用者裁定只先恢復單 qubit T1 的二階矩方法，改稱 cov，不再叫 heralding；heralding 只指依讀出分類篩 shot 的 post-selection。Adapter 用 `twotone/t1_cov`，recipe 用 `t1_cov`，依普通 `twotone/t1` 的 tag `twotone/ge/t1` 慣例保存成 `twotone/ge/t1_cov`。讀出改名 `pre_readout`、`post_readout`，移除前沒有 reset 欄位；使用者要求恢復時加上可選的 reset 來穩定 g/e 分佈，欄位只收脈衝類 reset。不給舊 `heralding/t1` 資料 alias 或載入路徑。

## 為什麼刪除後又恢復

2026-11-09，使用者要求刪除舊 heralding，因為使用者沒有用過也沒有讀過。`188409d1d` 刪了五個單 qubit 實驗和 recipe，以及 `zcu_tools.analysis.herald_transfer` 和測試。這批實驗有 heralding 的名字，卻不是[依讀出分類篩 shot 的 post-selection](2026-10-29-heralding-post-selection.md)。[原二階矩裁決](2026-11-02-herald-transfer-matrix.md)用兩次 IQ 讀出的聯合總和自校準轉移矩陣，不用 classifier；六分量與只用 C = 1 − tr J 判讀的規則沒有變。恢復 T1 時沿用二階矩自校準，裁決當時記在 `8348167a2` 的 ADR-0074。現行取數規則見 [ADR-0093〈Shot sums 與 heralding〉](../adr/0093-acquisition-reduction-and-masks.md#shot-sums-與-heralding)。

2026-11-19，使用者澄清要刪的是 heralding，不是 cov，並要求按共變異方法正名。當時執行層、Form 與 recipe API 已改過，不能直接 revert；盤點後確認 T1 要用的 `IQ`、`shot_sums`、`run_acquire_summed`、Form helper 與 recipe API 都還在。盤點時，這些入口的呼叫方式與刪除前相同，能依當時介面重寫；隨後[遮罩與 reducer 的改動](2026-11-20-herald-reset-shot-masks.md#tracker-與-processor-的定位重複)才把 summed 的 `processor=` 換成 `reducer=`。

## 選擇與限制

- **恢復範圍。** 使用者同意先加 T1、transfer helper 與測試。Amp Rabi、Len Rabi、Ramsey、Echo 當時沒有使用者，等有需求再加。
- **命名。** 不另開只含一個實驗的 `cov` 家族（`twotone/cov/t1`），也不當成普通 T1 的 `twotone/t1/cov` 子入口。兩案都會用 `analysis/cov.py`；目錄分別為 `zcu_lab/v2/twotone/cov/t1/` 和 `zcu_lab/v2/twotone/time_domain/t1/cov/`。使用者選 `twotone/t1_cov` 與 `zcu_lab/v2/twotone/time_domain/t1_cov/`，數值工具放在 `zcu_tools.analysis.cov_transfer`，公開 `selfcal_transfer` 和 `TransferResult`，行為與刪除前相同。使用者也選 `pre_readout`、`post_readout` 取代容易被誤解的 `herald`、`signal`。
- **存檔與序列。** 兩組六分量的 IQ 特徵軸改叫 `pre_readout_features`、`post_readout_features`，`sums` 是 float64，形狀為 `(N, 6, 6)`，N 為 delay 點數。沿用刪除前的單 tone `readout/pulse`。序列先選做脈衝 `Reset.Cfg`，再 `pre_readout`、π pulse、delay、`post_readout`。[另一項工作將 herald 做成 reset 模塊](2026-11-20-herald-reset-shot-masks.md)，這個實驗仍只收脈衝 reset，因為遮罩會改變 cov 自校準所用的聯合二階矩。
- **舊資料。** 遵循 [2026-11-19 單 qubit RB／IRB 合併時不留 alias 的裁決](2026-11-19-single-qubit-rb-irb-merge.md)，舊 tag 不另做讀取入口。

## 離線驗收沒有證明物理精度

FTF 在預設模擬偏壓下達不到二態辨識的秩門檻，Analyze 拒絕。驗收把未驅動的 spectator 偏壓移離 half-flux 並縮短讀出積分，才可辨識。線性 delay 的 T1 擬合為 169 ± 13 µs；衰減格點加脈衝 reset 得 175 ± 12 µs。換偏壓後沒有重校 π pulse，故只驗證流程與資料契約，不能作為實機結果。

Repo 依據為當時的 main `2b76fe05f` 與刪除 commit `188409d1d`。盤點與驗收工作檔未入庫；本文未記個別存檔欄位的驗收結果或兩組 `±` 的定義。當時的操作與結果讀法見[退役前版本](../storage-format-history/2026-12-29-t1-cov-retirement.md)的 `zcu_lab/v2/twotone/time_domain/t1_cov/guide.md`。
