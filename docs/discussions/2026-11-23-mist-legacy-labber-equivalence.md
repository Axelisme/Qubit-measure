---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0063-persistence-ownership.md
  - ../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本
  - ../adr/0072-module-boundaries.md#分層
  - 2026-11-23-coherence-native-shot-moments.md
  - 2026-11-23-mist-trace-propagated-sem.md
  - ../../migrations/README.md
basis:
  repo_commit: cd3ed7ab19150fbbfc0af41b98ab4d74e8755353
  external_sources: none
---

# 舊 MIST gain Labber 的同版轉換

## 結論

Designer 代裁、使用者 2026-11-23 追認：在離線遷移固定 `mist/gain`、`PowerDepCfg` 的原單 log 宣告。兩個 profile 證明等價才保留 fluxonium `1.28` 和 transmon `1.29`。不改 cfg 3.0、Labber 版式辨識、嚴格驗證或 manifest 規則，轉出的 Native 讀回時矩為 `None`。

## 為什麼不能沿用推導

歷史 reader 以 Native 變數推預期 log。Native 加可選六矩後，原本可轉的單 log 檔被要求有第二個 log，在同一版號下改被列為 pending。當代 Labber 雖仍匯出單 log，不能用它證明歷史身分、版式或 marker。[Native 加可選六矩的來由](2026-11-23-mist-trace-propagated-sem.md)在另一篇；本次只修歷史匯入，照 [coherence 的分開宣告](2026-11-23-coherence-native-shot-moments.md)處理，固定 MIST 的歷史輸入：`data` 的軸 Drive Power、訊號 Signal 都用 `a.u.`。轉出保留 float64 軸、complex128 資料，由當時的 Native spec 驗證。

不修改宣告會縮小同版接受範圍；直接升兩個 revision 則要用舊工具續跑或重驗。升版是無法證明等價時的另案，不自動採用。全面拆開歷史 registry 要逐一考證原版式、驗證規則和版號，超出這次範圍；也不為了離線讀檔撤回 Native 六矩。當時的 owner 見離線 registry（`c8cde6520:migrations/migration_experiments.py`）及[遷移說明](../../migrations/README.md)。

## 依據

### 等價證據的範圍

基線 `61f76a1f2` 已含 coherence、未改 MIST，和候選 `cd3ed7ab1` 對照；另以 `d79113199` 核對原宣告。兩 profile 各九次真 CLI 都成功結束，合成輸入有未標記單 log、較窄的數值 dtype、有 marker 正例及五個負例。CLI exit 0 不等於把負例轉出；另外比對拒絕診斷。比對 Native 值、dtype、軸、單位、cfg、metadata、拒絕原因及原檔 hash。

基線只轉 parameters 時，候選補轉、發布並驗了 Native。基線已發布但未清理時，續跑保留 assignment 與檔案指紋，也能 typed Load 舊目的。已清理的案例只驗 guard：回原報告，不重驗 parser 或 Native、不改檔。合成檔和執行收據未入庫；這不是實際歷史檔採用 marker 的證據，不涵蓋故障注入、真實遷移或其他歷史身分。
