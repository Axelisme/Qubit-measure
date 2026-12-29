---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0063-persistence-ownership.md
  - ../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本
  - ../adr/0072-module-boundaries.md#分層
  - 2026-11-22-amp-rabi-shot-moments.md
  - 2026-11-23-coherence-run-only-shot-sem.md
  - ../../migrations/README.md#legacy-resultdatabase--native-storage
basis:
  repo_commit: a077ffbd4f0b27b9a0fc9a1344174dab7d056fe8
  external_sources: none
---

# Coherence 的 shot 矩寫入 Native 檔

## 結論

使用者 2026-11-23 裁定 Mux Ramsey、Mux Echo 與單 qubit Echo 的 Native 新檔可保存同次 Run 的校正六矩。這取代[只在當次 Run 交接的保存決定](2026-11-23-coherence-run-only-shot-sem.md)：重載時用相同的 Analyze 選項，依同一選點、投影和公式重算 SEM；舊檔沒有矩仍可讀和擬合，不畫 SEM。Labber 不新增矩，Mux 兩個入口仍只匯出 `signals`、`actual_detunes`、`source_frequencies`。

使用者同日選擇固定三個歷史 Labber 輸入宣告、用當時的 Native spec 驗證轉出結果，並在證明等價後保留 fluxonium `1.28` 與 transmon `1.29`。不是一般免升版規則。

## 為什麼存矩而不存棒

同一次量測原本能畫棒，從同一份資料檔重做卻不能。直接存 SEM 會鎖死原投影，改方向時不能重算。與 [Amp Rabi](2026-11-22-amp-rabi-shot-moments.md) 相同，`iq_moments` 為可選變數，對每個 requested delay 存 `[N, ΣI, ΣQ, ΣI², ΣIQ, ΣQ²]` 六個 float64；Mux 另按 Run 的 tone 順序，單 Echo 沒有 tone 軸。只改保存和還原，不改 SEM、投影、略點或 Echo Stop。現行 [native 與 Labber 分工](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)說明為何矩不必進匯出。

## 為什麼單獨固定三個歷史輸入

轉換器原本從 Native 規格推舊 Labber 的 log。加可選矩後，沒有該 log 的合法舊檔反而列 pending。選定歷史規格留在離線 registry（`a077ffbd4:migrations/migration_experiments.py`），不是由現行 Labber 匯出選集反推。[遷移 README](../../migrations/README.md#legacy-resultdatabase--native-storage)所述工具已退役。當時的輸入宣告與 mapping revision 分別見 `a077ffbd4:migrations/migration_experiments.py` 和 `a077ffbd4:migrations/storage_mapping.py`。三筆是單 Echo `twotone/ge/t2echo` 的一個 `data`，及 `mux/time_domain/t2echo`、`mux/time_domain/t2ramsey` 各三個依序的 `signals`、`actual_detunes`、`source_frequencies`。沿用原 cfg 型別、軸、單位、dtype、嚴格驗證，不加 tag alias。轉出的 Native 讀回時 `iq_moments` 為 `None`，其他歷史宣告及 runtime Load 不變。

若同樣只固定三筆卻升版，同版 manifest 無法續跑或重驗；等價不能證明才另裁。若通用改採現行匯出選集，升版仍會改其他歷史輸入，不升則使同版 manifest 換規則。保持原推導也無法恢復合法舊檔。

## 等價證據的範圍

當時以基準 `a077ffbd4` 和候選 `39baf330` 驗兩個 profile 的離線 CLI（fluxonium 用同實作的排版前 tree `0eaa6b508`）。各比對整個 registry 的 81 筆 schema；每個 profile 的五份正例含單 Echo 一 log、兩個 Mux 各一份有 marker 及一份無 marker 的多 log 檔，轉出值與歷史 metadata 一致。錯 log 數及錯單位各一份，仍 pending，不發布 Native。兩個 profile 都用基準 CLI 建立部分完成與已完成的 manifest，再用候選續跑或重驗。每個 profile 的五筆 run assignments、entry identity、12 個已發布 Database 產物的 SHA256、inode 和 mtime 不變，resume guard 也不改。之後只調空 schema 的報錯時機、移除 Labber Save 不需的矩值檢查，不改三筆非空歷史宣告、歷史 reader 或發布。

僅驗合成資料與 manifest，未讀寫真實歷史資料；舊檔缺矩無法回算 SEM。原始工件未入庫，固定輸入宣告的 reader 回歸案例（`a077ffbd4:tests/migrations/test_legacy_labber.py`）保存選擇此接縫的可重現證據。
