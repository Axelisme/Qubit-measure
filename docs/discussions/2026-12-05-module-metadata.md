---
date: 2026-12-05
status: active
superseded_by: null
related:
  - ../adr/0063-persistence-ownership.md
  - ../adr/0089-inspect-document-commit.md
  - ../adr/0090-working-document-validation.md
  - ../adr/0074-flat-readout-module.md
basis:
  repo:
    main: de076f5488fbd0d446c425064f86665f5cdd44e3
    integration: c2215c65c678316cb8013f2ea43339f4f32b9692
  external_sources: none
---

# Module 的描述與量測摘要隨設定保存

## 結論

使用者 2026-12-05 選擇讓 module 自帶 `metadata`，不限於 pulse 或 readout，不在 waveform 另加。描述和量測品質是給人讀的，不參與實驗執行。資料隨 Library Spec 展開到 Cfg 和 program native cfg，讓人直接查 Run 的 `docs/cfg`，不必找另一份 Spec 快照。頂層 `desc` 搬到 `metadata.desc`，以獨立工具遷移。現行[保存範圍與版號分界](../adr/0090-working-document-validation.md#module-metadata)見 ADR-0090。

## 為什麼跟 module，不跟 component

當時 RB target fidelity 沒有寫回，Singleshot GE 的 fidelity 依作者指南只留在分析結果；在 component 記數字，slot 改綁後看不出資料已指錯 module，自動偵測再清掉也較複雜。使用者選讓寫入端命名的 mapping，不因每種新摘要都改 schema 或遷移，不在執行欄位旁加專用 `fidelity`。選擇可序列化資料而非只收純量或一層 list，才能帶可序列化的擬合摘要。[cfg_model README](../../lib/zcu_tools/cfg_model/README.md)有允許的 key、值及空 mapping 的意義。它不是 Library 的 provenance，所以不加 Run ID 或時間當來源記錄。

## 看與改是不同入口

當時生成器略過頂層 `desc`，提交其他欄位會用 Spec 預設、不保留舊值（舊 ADR-0065〈共用機制與領域 owner〉，見 Git `6fcb945d5^`）。留在頂層或變成一般表單欄位會讓給人看的資料分兩處。使用者選併入 metadata，由條目編輯器保留完整 Spec；Measure 的實驗表單暫不顯示，也不在 slot 選項旁顯示 fidelity。當時 Measure 的 Convert to inline 不帶原 module 的量測紀錄；[Form adapter 的 module 欄位規則](../../lib/zcu_tools/gui/form_adapter/README.md#guiform_adapter--從輸入型別生成-form)明列目前不複製 metadata，保留 ref 則仍會載入 metadata。

表單內嵌編輯表會擠占版面，使用者先選按鈕加彈窗，要求先看原型，最後選 Key／Value 表格加表單下方的常駐摘要。樹狀彈窗未採用，YAML 文字框不如表格能指出出錯列，只在 Name 旁放按鈕則看不到常駐摘要。摘要一行一個 `key = value`，`desc` 放第一，唯讀也能看。Library 條目編輯的 OK 提交，Cancel 不寫；Writeback 的 metadata OK 不寫 Library，Apply 才寫。現行操作分見 [Inspect 編輯](../../lib/zcu_tools/gui/session/README.md#inspect-的編輯與範本)和 [Writeback 的 OK、Save 與 Apply 分工](../../lib/zcu_tools/gui/app/measure/writeback/README.md#dialog-lifetime)。

Agent 不應因 GUI 不畫欄位就不能改同一份 Spec。當時沒有採用只能改檔後 reload 的方案，先選 `context.ml_edit` 或 `context.ml_create_from_role`，用 `["metadata"]` 換整份 mapping，或用 `["metadata", "<key>"]` 改一個 key，與同批其他 edits 一起驗證，錯了給路徑、不寫 Library。

## 寫回保留 Run 當時的資料

使用者保留[整個 module 提案](../../lib/zcu_tools/gui/app/measure/writeback/README.md#complete-module-proposals)。只改 metadata 的提案能在 Apply 時只補個別 key，但會多一種跨層提案，所以沒有新增。提案從 Run 捕捉的 Spec 出發，只改 producer 所負責的 key；對照受測 module 時忽略 metadata，等值 inline 副本也能對應。修改其他設定不清空摘要，也不讓實驗判斷別的實驗寫的值何時失效，那會增加實驗之間的耦合。若 Library 的 metadata 在 Run 後已變，Apply 仍寫提案的版本，差異列在 Changes from library，由人判斷。這和 CZ gate 寫回改其他欄仍保留 local-Z 修正的取捨相同。

首批選 Single-qubit RB 與單 qubit／mux GE，不把工作疊在還未落地的 CZ gate module 上。兩邊可並行，後落地的一方再核對整合。各族的鍵和寫回條件見 [RB guide](../../zcu_lab/v2/twotone/rb/guide.md)、[Singleshot GE guide](../../zcu_lab/v2/singleshot/ge/guide.md)和 [Mux GE guide](../../zcu_lab/v2/mux/singleshot_ge/guide.md)。使用者因此推翻 GE fidelity 只留在分析結果的規則，改隨 readout 保存；`ge_s` 仍只留分析結果。兩者都不寫成 point 參數。

## 為什麼不升 Library 或實驗 cfg 版號

使用者要獨立的單次遷移，不加 Library 升級鏈、不延伸長期 CLI、框架不辨識舊欄位。工具預設只預覽，套用前備份，已存在 `metadata.desc` 就報衝突不覆寫。此次只交工具，既有資料由使用者另指派 agent 遷移；用法見[版本歷程的離線遷移](../storage-format-history/module-descriptions.md#library)。和[平鋪 readout](../adr/0074-flat-readout-module.md#表單與持久資料)要手動重建不同，這次只搬描述；兩者都不加相容讀取。

Library header 和容器沒改，並行的 CZ gate 因新 `gates` 分組才由 2.0 升 2.1。Native Load 可分別忽略舊 `desc` 或新 metadata，使用者確認不升實驗 cfg 版號，避免相容 Run 失去 cfg。這不是[實驗自身持久欄位改名或移除](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)的 major 規則。

## 留下的問題

使用者當時把 `context.ml_edit` 的一般欄位用 Form wrapper 而非 Spec 定址判為瑕疵，要求登記另議。Measure 的 metadata 呈現尚未定；兩個 CZ RB 入口（普通與 heralded）都等 CZ gate module 落地再處理 fidelity 寫回。當時還要在 ADR 補一條共用顯示欄位的版號例外，現行落在 [ADR-0090〈Module metadata〉](../adr/0090-working-document-validation.md#module-metadata)。

## 後記

同日稍後，使用者裁定改 parameters、library 和 aliases 一律直接編輯檔案後 `context.reload`。早先的兩個 module RPC 和 wrapper 定址問題隨移除而退役；metadata 直接改 `library.yaml` 的 mapping。GUI 與 agent 仍用各自的入口改同一份 Spec。見[Agent 編輯討論](2026-12-05-agent-edit-contract.md)與 [ADR-0075〈Agent 編輯規則〉](../adr/0075-agent-interface-layers.md#agent-編輯規則)。原工作檔、問答與 UI 原型未入庫。
