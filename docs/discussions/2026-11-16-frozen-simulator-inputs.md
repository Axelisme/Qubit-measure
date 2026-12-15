---
date: 2026-11-16
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
basis:
  repo_commit: 2a537164567bb157550bfc82c043a5545e85c9ee
---

# 模擬器場景凍結與參考解的數值交接（入庫方案已取代）

## 結論

當時把固定場景先編譯或直接宣告成數值，交給 `simulate.evolution` 凍結。場景 producer 擁有模型與 pulse 控制，codec 不建裝置或求解，獨立 solver 留在 tests，參考解沿用 NPZ cache。原先讓 gzip 數值進 Git 的方案已由[每筆一檔的 repo 共用快取與清單](2026-11-16-frozen-scene-storage.md)接替；交接的責任並未隨遷移撤回。

## 為什麼凍結數值，而不是重建

原量表直接 import accuracy 案例與 tests 的 solver；改 frontend、模型或案例也會改量測輸入，版本耗時差可能混入場景差。沿用對 tests 的直接依賴改動最少，卻固定不了模型和案例表的邊界。使用者 2026-11-15 要求模擬測試分開 frontend、backend、kernel、dispatch，不做 e2e 測試；研究可以使用便利的依賴，持久工具則不要依賴作者可能改動的東西。

每次從固定參數重建再比 hash，雖能拒絕不同輸入，仍不能讓舊場景脫離新前端。凍結編譯後的 batch、初態、逐 level 模型，讀端才不必重建或編譯。場景用 tools 自持的具名 `Scene`，測試也直接建這個型別，不為舊 fixture 加 Protocol。Single／integer 共用的編譯和資源生命週期由 builder owner 持有，場景檔留下控制宣告；拆分按職責，不按行數。凍結資料不讀使用者環境 YAML、不 import lab 實驗，也不保存任意 Python builder、裝置佈局或 mutable routing history。

另建 reference bundle 會造第二份 key 和清單。當時沿用 NPZ 與 key：完整去身份的物理輸入、兩組 tolerance、version 1、convergence limit `2e-6`；每類場景只有一個指定 solver，不再加 solver identity。Tests 側 caller 對 synthetic、real 兩份 manifest 明示 solver，不從名稱、metadata 猜，不在失敗後換求解器。Production 演化不能當自己的獨立參考；讀端 miss 時不重解，以免量測前置檢查混入求解；準備參考解需另行授權。

唯一共用 cache 的 20 個 NPZ 沒涵蓋 116 個舊 synthetic 場景，不能新算一批冒充歷史命中。Synthetic 因此只核原 key，real 另查既有 cache-only 命中。Key 對照靠乾淨基準中的原函式，將完整 canonical physical 值交給新 codec，避免拿兩個已共用同一 key 函式的入口互比。

## 原容器與後續遷移

以 `2a5371645` 為紀錄基準的舊盤點中，19 筆共 52,152,956 bytes compact JSON，主要是長 shaped 序列的每個 track 都保存完整包絡，造成重複。這是整批容量，非耗時；原證據未入庫，本文沒有記精確的建構 checkout。當時用 stdlib gzip、固定 mtime 為 0、不寫檔名，不因壓縮而改 array schema 或去重。Raw 壓縮解壓 byte identity 只證明 gzip 無損；新外層 metadata 改了，不要求新舊全檔相同。Codec 管容器版次、唯一 name 和 hash；tools 的 reason、category、families、routes、companions 移到 codec 不解讀的 JSON `metadata`。要求同輸入寫兩次得到相同 bytes，換容器前後，每筆 physical 的 canonical bytes、point order、兩個 hash 和 reference key 不變。

舊報表的 `inputs.json` 原擬只在 reader 遷移時保留，不增加兩種容器的相容 reader；之後擬用公開 writer 或記 manifest、record 名稱與兩個 hash，不讓兩端各持有容器版面。使用者隨後要求 Git 只留小清單，原 gzip 歸檔選項也被撤回。[整批 cache-only 記錄](2026-11-16-family-pareto-cache-only.md) 交代四欄 record 身份與舊 archive/helper 退休。[共用快取的遷移與重建](2026-11-16-frozen-scene-storage.md#遷移重建與查找)記首次沿用舊 19 筆 payload、保留身份與未完成的冷重建。11-17 落地前另核對，歷史不含舊兩包 gzip。11-22 又裁定 [physical v2 隔離根](2026-11-23-frozen-physical-v2.md)，保留舊 `scenes/v1`，不搬舊 payload。

要新增或更改場景仍須重新凍結，參考解另行核准成本。單段 kernel 與完整序列不是同一輸入，不能用裁切片段冒充完整序列。現行的 codec、key 和讀寫責任見 [ADR-0096〈凍結數值輸入與參考解交接〉](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接) 及 [ADR-0096〈凍結數值輸入與參考解交接〉](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)；[Tools README〈Freeze numeric scenes〉](../../tools/README.md#freeze-numeric-scenes) 列現行來源和重建操作。
