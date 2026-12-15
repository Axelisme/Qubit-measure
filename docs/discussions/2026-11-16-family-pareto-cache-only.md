---
date: 2026-11-16
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../../tools/README.md
  - ../../tools/family_pareto.py
  - ../../tools/family_pareto_reference.py
  - ../../tools/family_pareto_results.py
basis:
  repo_commit: 53b368d71ac6fbce49e7afa0add02646433f8bce
  external_sources: none
---

# Family 量表改為整批 cache-only

## 結論

當時量表先讀齊整批參考解才量測，缺任何一筆就列出全部缺失名稱和 key；`--check-references` 只檢查快取，不啟動 Engine。整批 preflight 的決定沒有被後續存放遷移撤回；過渡用的 `--manifest` 和舊 archive 則退場，改讀 Git 小清單，當時數值則移到[共用快取](2026-11-16-frozen-scene-storage.md)。[11-17 選集裁定](2026-11-17-pareto-selection-and-scene-append.md)記那次保留原選集的規則；現行庫與參考預查分見 [Tools README〈Freeze numeric scenes〉](../../tools/README.md#freeze-numeric-scenes)和[〈Single scenario remeasurement〉](../../tools/README.md#single-scenario-remeasurement)。

## 為何先查完整批

舊量表結合建場景、求解參考解和計時。後一筆 miss 可能發生在前一筆已開始計時之後，也可能在量測流程內啟動獨立 solver。逐筆讀可以省前置記憶體，但不能保證整批都準備好。當時讓 `run_table` 在所有 policy 之前讀齊參考；相同 physics、不同 model identity 共用一個 reference 物件。即使使用者先跑過 check，量測自己的入口仍重做 preflight。Check 輸出名稱、key、收斂誤差與載入時間，讓人先確認快取再申請計時。

沒有把原本允許求解的 `--prepare-references` 偷換成只讀：改名 `--check-references`，並移除 `--freeze-inputs`、`--include-synthetic`、`--reference-cache-only` 和 `run_table(reference_solver=...)`，保留 `--reference-cache DIR`。Miss 時由 tests 側 producer 另取授權補解，不在 tools 注入 solver、換 solver 或為舊測試留抽象；舊的「只求解一次」斷言改驗物理相同、model identity 不同的兩列拿到同一 reference。沒有更改 NPZ、key 或加入 solver identity，仍能讀既有資料。Report 所需結果型別和 dominance 從 runner 移到 `family_pareto_results`；誤差與資格規則未改。

不保留 `--freeze-inputs` 作每份 report 的歸檔。複製[兩包舊 gzip 的容量盤點](2026-11-16-frozen-scene-storage.md#問題)所列資料不會增加物理資訊；當時估算版本化索引約 4.9 KB。本文以 `53b368d71` 為 repo 基準；估算工作檔未入庫，本文沒有記該估算的精確 checkout。

## 過渡接縫與接替

1. 起初 `--scenario NAME` 恰選一筆，可搭單一 `--manifest`。零筆在計時前列合法名稱；多筆列來源，不取第一筆。沒為多 manifest 或 category 加旗標，當時沒有 caller。起初只把現有來源與舊 archive 集中到同一接縫。舊 gzip bytes 沒改，也不先發布短命的預設來源或 report 身份格式，免得下一步還要維護相容。
2. 使用者 11-16 要求凍結數值不入庫，Git 只留名稱與 hash。當天後續裁決把 report 身份固定為有序的 `{name, physical_sha256, oracle_sha256, metadata_sha256}`，加原有 HEAD／tree／dirty。Metadata 用公開的 `simulate.evolution.digest(record.metadata)`，摘要沿用欄名 `manifest_sha256` 但改存有序身份的 digest。當時的 `family_pareto.select_inputs` 暫讀現有 tools/data 供整合；成對 adapter 不必解析存放版面。
3. 接縫遷移退休 `freeze_manifest`、caller、舊 archive 和量測 `main(inputs=...)`。Producer 的 `main(argv, inputs=...)` 沒改。CLI 驗證以臨時凍結 manifest 走公開接縫。Pytest 用公開接縫重驗原 producer 的 `random_gate_sequence`、`random_shaped_gate_sequence` 與 `carrier_sweep`，各以兩次全新建構比較 physical／oracle hash，不做整批重建；其餘場景交由存放 prepare 核對清單。
4. 11-17 後記記下替換結果：單一 `--index PATH` 取代 `--manifest`，仍可搭嚴格單選 `--scenario NAME`。都不給時讀兩份清單，再選 Pareto 預設名稱集合。Report 場景身份不含清單路徑或檔案 SHA，逐筆身份不變。這不限制把原 CLI 參數寫入執行 provenance。[原單場景重測](2026-11-14-family-pareto-remeasurement.md) 可查這之前的建構與求解流程。

原先的過渡停點不再阻擋 consumer 遷移，但存放與大檔歷史仍須在 landing 前處理。這次沒改 mode transition 或時鐘。Exclusion estimator 與測試交後案，原歸屬裁決與不得執行量測的限制仍有效。另案才完成[舊 helper 與唯一測試退休](2026-11-16-exclusion-estimator-retirement.md)和[共用計時 owner](2026-11-16-shared-simulator-measurement.md)。現行工具與 codec 的分工見 [ADR-0096〈凍結數值輸入與參考解交接〉](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)及 [ADR-0096〈凍結數值輸入與參考解交接〉](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)。原工作紀錄未入庫；本文沒有記每個工具細項的個別裁定者與日期。
