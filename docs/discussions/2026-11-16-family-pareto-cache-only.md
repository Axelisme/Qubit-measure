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

當時量表先讀齊整批參考解才量測，缺任何一筆就列出全部缺失名稱和 key；`--check-references` 只檢查快取，不啟動 Engine。整批 preflight 的決定沒有被後續存放遷移撤回；過渡用的 `--manifest` 和舊 archive 則退場，改讀[共用快取的小清單](2026-11-16-frozen-scene-storage.md)。後續操作及預設選集見 [Tools README〈Freeze numeric scenes〉](../../tools/README.md#freeze-numeric-scenes)和[選集與明確新增場景的裁定](2026-11-17-pareto-selection-and-scene-append.md)。

## 為何先查完整批

舊量表結合建場景、求解參考解和計時。後一筆 miss 可能發生在前一筆已開始計時之後，還會在量測流程中啟動未核准的求解。逐筆讀可以省前置記憶體，但不能保證整批都準備好。當時讓 `run_table` 在所有 policy 之前讀齊參考；相同 physics、不同 model identity 共用一個 reference 物件。即使使用者先跑過 check，量測自己的入口仍重做 preflight。Check 輸出名稱、key、收斂誤差與載入時間，讓人先確認快取再申請計時。

沒有把原本允許求解的 `--prepare-references` 偷換成只讀：改名 `--check-references`，並移除 `--freeze-inputs`、`--include-synthetic`、`--reference-cache-only` 和 `run_table(reference_solver=...)`，保留 `--reference-cache DIR`。Miss 時由 tests 側 producer 另取授權補解，不在 tools 注入 solver、換 solver 或為舊測試留抽象；舊的「只求解一次」斷言改驗物理相同的兩列拿到同一 reference。沒有更改 NPZ、key 或加入 solver identity，仍能讀既有資料。Report 所需結果型別和 dominance 從 runner 移到 `family_pareto_results`；誤差與資格規則未改。

不保留 `--freeze-inputs` 作每份 report 的歸檔。按當時的 19 筆資料盤點，兩個 gzip 合計 10,374,837 bytes，複製也不會增加物理資訊；當時估算版本化索引約 4.9 KB。[存放討論](2026-11-16-frozen-scene-storage.md) 有舊容量分項。比較基準是 `53b368d71` 的遷移記錄所列來源；估算工作檔未入庫，本文沒有記該估算的精確 checkout。

## 過渡接縫與接替

1. 起初 `--scenario NAME` 恰選一筆，可搭單一 `--manifest`。零筆在計時前列合法名稱；多筆列來源，不取第一筆。沒為多 manifest 或 category 加旗標，當時沒有 caller。消費接縫先收斂，並未因此完成預設來源的替換。
2. 使用者 11-16 要求凍結數值不入庫，Git 只留名稱與 hash。當天後續裁決把 report 身份固定為有序的 `{name, physical_sha256, oracle_sha256, metadata_sha256}`，加原有 HEAD／tree／dirty。Metadata 用公開的 `simulate.evolution.digest(record.metadata)`，摘要沿用欄名 `manifest_sha256` 但改存有序身份的 digest。當時的 `family_pareto.select_inputs` 暫讀現有 tools/data 供整合；成對 adapter 不必解析存放版面。
3. 接縫遷移退休 `freeze_manifest`、caller、舊 archive 和量測 `main(inputs=...)`。Producer 的 `main(argv, inputs=...)` 沒改。CLI 驗證以臨時凍結 manifest 走公開接縫，兩種 random gate 與一個固定 carrier 各以兩次全新建構比較 physical／oracle hash，不做整批重建；其餘場景交由存放 prepare 核對清單。
4. 11-17 後記記下替換結果：單一 `--index PATH` 取代 `--manifest`，仍可搭嚴格單選 `--scenario NAME`。都不給時讀兩份清單，再選 Pareto 預設名稱集合。Report 不記清單路徑或檔案 SHA，逐筆身份不變。[原單場景重測](2026-11-14-family-pareto-remeasurement.md) 可查這之前的建構與求解流程。

上述交付沒有改 mode transition 或時計，也沒有處理大檔歷史。另案完成[舊 helper 與唯一測試退休](2026-11-16-exclusion-estimator-retirement.md)和[共用計時 owner](2026-11-16-shared-simulator-measurement.md)。現行工具與 codec 的分工見 [ADR-0072〈開發工具的數值交接〉](../adr/0072-module-boundaries.md)及 [ADR-0078〈凍結數值輸入與參考解交接〉](../adr/0078-evolution-module-boundary.md)。原工作紀錄未入庫。
