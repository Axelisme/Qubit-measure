# 存檔格式變更歷程

**讀者：** operator、lab-author、framework-dev、agent。拿到舊資料與現行程式不符時，從這裡查格式在何時、哪個 commit 改變，以及舊資料怎麼處理。

一列是一次影響長期保存資料的變更，新的在上。日期與 commit 指引入變更的程式 commit；repo 以 `--no-ff` 合併，這些 hash 在 main 上不變。括號內是同批的其他 commit。「資料中的識別」照抄檔案裡的字串，可以用舊檔中的檔頭、key、tag 或實驗名直接搜尋本表。

改動會影響長期保存的資料時，在同一個 task 加一列，並在本目錄寫詳細條目。這類資料包括 library、point 參數與 aliases、records、predictor、存檔的 HDF5／NPZ／JSON，以及實驗 cfg 的 `cfg_schema_version` major。

| 日期 | Commit | 變更 | 資料中的識別 | 舊資料處理 |
| --- | --- | --- | --- | --- |
| 2026-12-17 | `5c8829984` | [一般讀出 Auto Optimize：搜尋紀錄與獨立補量](2026-12-17-ro-optimize-auto-search.md) | Tag `twotone/ge/ro_optimize/auto`；`cfg_schema_version: 4.0`；變數 `ge_sums`、`coarse`、`rounds` | 現行 Load 拒讀 3.0；用 `f32142c2e` 離線讀取。歷史匯入保留原檔並列 pending。 |
| 2026-12-17 | `bdcf66f4b` | [Readout auto tuning 的搜尋紀錄](2026-12-17-readout-tune-auto.md) | Tag `readout_tune_auto`；`cfg_schema_version: 3.0`；變數 `point_freq`、`point_gain`、`point_length`、`iterations`、`sums`、`coarse`、`rounds`、`confirm_point`、`confirm_sums` | 新格式；既有讀出鏈單軸調參的檔案不變。 |
| 2026-12-17 | `ae74321d6`（`c1d297ef8`） | [Fluxdep spectrums v3](fluxdep-spectrums-v3.md#寫入與升級) 依各譜遮罩篩點，不再保存距離門檻。Fit 改存解釋點數，不存距離分數或殘差。 | HDF5 根 attrs `format=zcu.fluxdep-spectrums`、`version=3`；新 `fit/explained/`；舊 `selection/` attr `min_distance`、`fit/` attr `best_distance` 和 `fit/quality/` | 舊 v3 直接開啟。忽略舊欄位，不轉換遮罩或統計；再次存檔省略舊欄位。 |
| 2026-12-17 | `6b8d4c79b` | [自動讀出搜尋的長度改為 ADC 窗](2026-12-17-readout-auto-length.md)。格式不變。 | Tag `twotone/ge/ro_optimize/auto`；`cfg_schema_version: 3.0`；變數 `readout_length` | 當時照讀、不換算；現行版本[不再讀取 3.0 檔](2026-12-17-ro-optimize-auto-search.md#舊檔怎麼讀)。 |
| 2026-12-16 | `cf8907fae` | [Predictor v2](predictor-v2.md) 的 flux frame 改由所有已對齊的譜推導，格式不變。 | JSON `format: zcu.predictor`、`version: 2`；`flux: {offset, period, unit}` | 舊 v2 檔照常讀取，不需轉換。 |
| 2026-12-15 | `2e74266c4` | [Fluxdep spectrums v3](fluxdep-spectrums-v3.md) | HDF5 根 attrs `format=zcu.fluxdep-spectrums`、`version=3`；`spectrums/` 下的 `source` attr | 共用 reader 只讀 v3；舊檔用 [`migrations.upgrade_spectrums`](fluxdep-spectrums-v3.md#離線升級) 預覽及備份後轉換。 |
| 2026-12-14 | `e30a92ff9` | [舊匯入 run 目錄加上實驗名](2026-12-14-legacy-run-names.md) | `producer=zcu_tools offline historical import`；`groups/legacy` attrs `experiment`、`run_id` | 用 `migrations.rename_legacy_runs` 逐 entry 預覽與改名；保留完整 run_id 尾碼、檔案與匯入報告。 |
| 2026-12-13 | `d6e60b274` | [四個讀出鏈實驗改存正規化 IQ 的總和](2026-12-13-readout-normalization.md)。欄位與格式不變。 | `sums`；`readout_chain_t1`、`readout_tune_freq`、`readout_tune_power`、`readout_tune_length` | 同版舊檔的和仍是原始擷取單位；讀取不辨識、不換算。 |
| 2026-12-12 | `88500f9e3` | [T1 讀出鏈樣本紀錄的單側上限](2026-12-12-readout-chain-t1-sample-upper-limit.md)。點估計和上限分欄。 | `t1_upper95_us` | 舊列照讀，不補欄；缺少欄位的舊列不能靠它辨識單側上限。 |
| 2026-12-12 | `ce1e29077` | <a id="readout-chain-t1-stats49"></a>[T1 讀出鏈的 49 個總和](2026-12-12-readout-chain-t1-stats49.md)。Tag `readout_chain_t1`；`cfg_schema_version: 4.0`；grouped 變數 `sums`、`block_counts`、`pair_counts`。 | `n90_sums`；`/vars: missing variables ['block_counts', 'pair_counts', 'sums']` | 3.0 的 N90 總和與 cycle 數無法還原新統計量，現行程式不讀；用 `480c1e279` 讀取舊結果。 |
| 2026-12-12 | `efea2f46e`（`3e066210a`） | [量測參數快照移除 names，Notebook 開始記解析後的 roles](2026-12-12-parameter-snapshot-names.md) | `docs/metadata.parameter_snapshot.names`、`parameter_snapshot.aliases`、`snapshot.roles`、`acquired.roles` | Load 忽略舊檔的 `names`，用同份快照的 `aliases` 解析。不替舊 Run 補 roles。 |
| 2026-12-11 | `bc69e4a04` | [Notebook 量測的目的地文件快照](2026-12-11-notebook-parameter-snapshot.md) | `docs/metadata.parameter_snapshot`、`snapshot.point` | 讀取舊檔原有內容。缺少文件快照時使用既有的空環境行為。 |
| 2026-12-08 | `8444449d6` | [模擬器 debug capture guard 計數](2026-12-08-simulator-debug-routing-guards.md) | `capture_metadata_version: "routing-guards-v1"`、`guard_failed_by_family`、`guard_unchecked_by_family` | 舊 physical v3 檔可指定路徑照讀。缺的版本與計數顯示為 `null`，原檔不改。 |
| 2026-12-06 | `efdab84db`、`87148466f` | [五發讀出調參的 56 個總和](2026-12-06-readout-chain-t1-and-tuning.md#讀出調參) | Tag `readout_tune_power`、`readout_tune_length`、`readout_tune_freq`；`cfg_schema_version: 3.0`；變數 `sums` | 新格式，沒有舊檔要遷移；與已退役的 `twotone/ro_optimize/chain_*`、`rpi_*` 是不同實驗 |
| 2026-12-05 | `4c9717dbf`（`2a5fc8d0c`） | [T1 讀出鏈的 N90 總和](2026-12-06-readout-chain-t1-and-tuning.md#t1-讀出鏈) | Tag `readout_chain_t1`；`cfg_schema_version: 3.0`；grouped 變數 `n90_sums`、`cycle_counts` | 新格式，沒有舊檔要遷移；與已退役的 `chain/t1` 是不同實驗 |
| 2026-12-05 | `6fcb945d5`（`1bbebfb61`、`966791bc4`） | [Module 描述移入 metadata](module-descriptions.md) | Library 條目的 `metadata: {desc: …}`；舊條目的頂層 `desc`；`format_version` 不變（2.0 或 2.1） | 舊條目的頂層 `desc` 列為 invalid entry，用離線工具預覽及轉換；舊 Run 照常 Load，不改檔，`cfg_schema_version` 不升 |
| 2026-12-05 | `4d8607bda`（`b3c8c8b92`） | [Module library 2.1：`gates` 分區與 `gate/cz`](2026-12-05-cz-gate-module.md#module-library-21) | `format: zcu.module-library`、`format_version: '2.1'`；元件下的 `gates`、`type: gate/cz` | 2.0 照常讀取，第一次實際 edit 寫成 2.1；clone 保留來源 bytes；子 pulse 寫成 key 的 gate 列為 invalid entry |
| 2026-12-05 | `b9476b3f8`、`c3c08d6a3`、`0dcaadd44`（`7521adbc8`） | [CZ 改由 `$coupler.module.cz` 選用](2026-12-05-cz-gate-module.md#point-上的-cz-位置) | 新 `$coupler.module.cz`；舊 `$coupler.module.cz_qubit1`／`cz_qubit2`（更早 `cz_f1`／`cz_f2`）、`$coupler.ext.cz_phase` | Runtime 不讀舊位置、不改檔，依 two-qubit 指南手動重綁 |
| 2026-12-05 | `b9476b3f8`、`c3c08d6a3`、`0dcaadd44` | [15 個 two_qubit／heralded 實驗的 cfg `drive` 併為 `gate`](2026-12-05-cz-gate-module.md#實驗-cfg-schema-major) | `cfg_schema_version`，例如 `two_qubit/rb` 8.0 → 9.0；完整清單見條目 | 舊結果照常 Load 資料與 metadata，不還原 cfg |
| 2026-12-03 | `9df52f164` | [舊讀出鏈實驗退役](2026-12-03-readout-chain-removal.md) | 例如 `chain/t1`、`twotone/chain`、`twotone/ro_optimize/chain_freq`、`twotone/ro_optimize/rpi_freq`；完整 tag 見條目 | 現行 GUI 不載入或重新分析；不改原檔。需要時從刪除前的 `f38c8a925` 離線讀取 |
| 2026-12-03 | `d2f225499` | [模擬器 debug capture physical v3](2026-12-03-simulator-debug-physical-v3.md) | `capture-*.json.gz` 中的 `"version":2` 或 `"version":3`、`inputs`、選用的 `coherence_groups` | v3 reader 拒讀 v2；用 v2 checkout 檢視舊檔，不覆寫原檔 |
| 2026-12-02 | `6a38c016c` | [Arb formula recipe 渲染密度](arb-formula-render-density.md) | NPZ `recipe_json` 的 `render_samples_per_us` | 舊 recipe 照常讀取，不補欄位；舊版 recipe reader 拒讀帶新欄位的資產 |
| 2026-12-02 | `f10efea4f` | [FAST-DRAG 設計檔 v1](fast-drag-design-v1.md) | JSON `format: zcu.fast_drag_design`、`version: 1` | 新格式，沒有舊檔要遷移；未知版本拒讀 |
| 2026-11-03 | `90b7c640a` | [Readout power QND second-order IQ sums](2026-11-01-readout-power-qnd.md#second-order-iq-sums-2026-11-03) | 同一 `power_qnd` tag；`sums` 由 `(Ngain, 8, 3, 3, 3, 3)` 改為 `(Ngain, 8, 6, 6)` | 新 reader 拒絕舊六軸檔；用相符的舊版讀取，不改原檔 |
| 2026-11-01 | `91232f13a` | [Readout power QND](2026-11-01-readout-power-qnd.md) | Tag `twotone/ro_optimize/power_qnd`；舊 tag `twotone/ge/ro_optimize/gain` | 新 tag 與 grouped paired-IQ sums 取代 SNR-only power；舊 tag 明確拒讀，無法由 SNR 重建 QND moments |
| 2026-11-01 | `b76c50766` | [Readout optimization SNR dtype](2026-11-01-readout-optimization-snr-dtype.md) | Tag `twotone/ge/ro_optimize/freq`、`twotone/ge/ro_optimize/gain` 的 `signals` dtype float64（舊為 complex128） | 舊檔的零虛部 complex SNR 照常讀回，不重寫檔案 |
| 2026-11-01 | `ee2cf26ae` | [MIST drive-frequency native 軸順序](2026-11-01-mist-drive-frequency-axes.md) | Tag `mist/power_dep/drive_freq`；`data` 維度依序為 `Pulse frequency`、`Pulse gain` | 舊方陣檔的 gain 軸在前，Load 明確拒絕；目前無轉換工具，原檔不改不刪 |
| 2026-10-29 | `a4565c1e6` | [Entry／point 文件檔名](document-file-names.md) | 檔名 `parameters.yaml`、`library.yaml`、`aliases.yaml`；舊名 `setup.yaml`、`point.yaml`、`module_cfg.yaml` | 先用原 CLI 的 `--scope filenames` 備份改名，再按需升級內容；runtime 不讀舊名 |
| 2026-10-28 | `0bcf6147a`（`dc5746e5d`、`82b897be2`、`25d3134af`、`69a634620`） | [Entry 名稱與量測參數快照](2026-10-28-entry-names-and-run-parameters.md) | `docs/metadata` 的 `snapshot.entry_name`、`parameter_snapshot`；不再有 `general.entry_id` | Entry 移除 UUID，Run 保存參數環境；Load 不讀 live point，Save 依目前 roots 與記錄名稱寫入 |
| 2026-10-28 | `b2705f35a` | [移除模組來源](2026-10-28-remove-module-provenance.md) | `format: zcu.module-library`、`format_version: '2.0'`，不再有頂層 `provenance` | 讀取忽略舊 provenance、不改檔；非空寫入自然移除；clone 不匯入事件 |
| 2026-10-27 | `2a6f685d3` | [Component schema 版本](parameter-schema-version.md) | YAML 頂層 `schema_version` | 明確執行長期 upgrade；runtime 不猜版本或改檔 |
| 2026-10-27 | `c2ecc8e09`（`f03e7c8ab`、`17d87057c`） | [Component flux v3](component-flux-v3.md) | YAML `schema_version: 3`、`flux: {offset, period}`、`flux_dev` | V1→v2→v3 保留主儀器 half 分支、不 mod 1；coil 舊 half／int 列報告並提醒重校 |
| 2026-10-27 | `2254bf410`（`107678a15`） | [Component flux v1→v2，歷史](component-flux.md) | YAML `schema_version: 2`、`flux.<device>.{half, integer, period}`、`flux_source` | 保留 main v2 參考點語義，由現行升級鏈轉為 v3 |
| 2026-10-27 | `17d87057c`（`450ffa07f`） | [Record flux frame](flux-frame.md) | JSONL `flux_frame: {offset, period: {<device>: …}}`；CSV `flux_frame.offset`、`flux_frame.period.<device>` | 舊 records 不重寫；作者確認校準後明確轉換分析副本或提供 fallback |
| 2026-10-27 | `beb5d0182`（`04f43c72e`） | [Predictor v2](predictor-v2.md) | JSON `format: zcu.predictor`、`version: 2`，能量與 `flux: {offset, period, unit}` 分開 | Entry upgrade 預覽／備份替換；runtime 拒讀 v1 |
| 2026-10-27 | `12ee05f5f`（`a49e684b0`） | [Fluxdep spectrums v2](fluxdep-spectrums-v2.md) | HDF5 根 attrs `format=zcu.fluxdep-spectrums`、`version=2`；舊檔沒有這兩個 attr | 現行 [離線升級](fluxdep-spectrums-v3.md#離線升級) 將 v2 與未標版檔案轉成 v3。 |
| 2026-10-27 | `bbdc3897f` | [Record component 信封](record-component.md) | JSONL 列含 `component` | 舊列照常讀取，不補寫 |
| 2026-10-27 | `9fb9f2bfb`（`1e756a1ed`） | [Labber 目標身分與 caller 命名](2026-10-27-labber-identity.md) | Labber comment JSON 的 `snapshot: {point, roles}` | Labber 與 native 路徑改用 caller 的 save_stem；當時不改舊輸出，2026-12-14 只為上述歷史匯入目錄新增改名工具 |
| 2026-10-27 | `d2cef6a3f` | [移除 acquisition facts](2026-10-26-remove-acquisition-facts.md) | `docs/metadata`、journal `operation`、`record.json` 的 `operations[i]` 不再有 `acquisitions`；`summary.json` 不再有 `early_stops`、`acquire_retries` | 舊 acquisitions key 只讀取忽略；條目檔名的 2026-10-26 是裁決日 |
| 2026-10-25 | `1a684aa75`（`78a47741b`） | [Record device 值歸屬](record-devices.md) | JSONL `devices.<name>.value`、`value_unit`；舊列為 flat `dev_value`、`dev_unit` | 同一長期 upgrade CLI 由 operator 宣告名稱，不補 frame／component |
| 2026-10-06 | `56cd6c22f`（`06465058f`、`b41f0153f`） | [舊 result／Database 與 sample CSV 遷入 native entry](2026-10-11-legacy-storage-and-sample-csv.md) | 目的 HDF5 根 `format="zcu.container"`；JSONL `dev_value`、`dev_unit` | 離線轉換工具；commit 是遷移 CLI 的起點，目的格式來自更早與之後的多個 commit |
